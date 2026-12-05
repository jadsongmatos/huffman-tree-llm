#!/usr/bin/env python3
"""
tree_attention - atencao restrita pela arvore executada so nos blocos que tem celulas visiveis.

A mascara do SmolTree (smol_tree.TreeRunner._mask) deixa a consulta t ler a chave s se s <= t e
o no do caminho do alvo de t e o no do token de s coincidem, mais a chave da posicao 0 (o sink
do SmolLM3), sempre visivel. Na ordem original das posicoes as celulas visiveis ficam
espalhadas e todo bloco 128 x 128 tem alguma, entao um kernel por blocos nao pula nada.

Aqui, por camada, as consultas sao reordenadas por (no do caminho, posicao) e as chaves por (no
do token, posicao), com a chave 0 na frente. Nessa ordem as chaves visiveis a uma consulta sao
um intervalo contiguo [lo, hi] mais a chave 0, e so os pares (bloco de consultas, bloco de
chaves) dos mesmos grupos tem celulas visiveis. Os metadados sao um BlockMask (blocos
parciais, onde a mascara e avaliada, e cheios, onde nao e), o formato que a FlexAttention do
PyTorch e o FlashAttention-4 do Kernel Hub do Hugging Face consomem.

Backends (`make_backend`):
  flex     torch.nn.attention.flex_attention com o BlockMask; compilada em CUDA (Triton,
           forward e backward em SM80+). Na CPU roda a versao de referencia, que materializa
           os escores e nao pula blocos.
  fa4      flash_attn_func de kernels-community/flash-attn4 (versao 2), carregado com
           kernels.get_kernel: mask_mod CuTe que le lo/hi como aux_tensors e os blocos como
           block_sparse_tensors. Forward e backward em SM90/SM100 (H100/H200, B200/B300); em
           SM8x o kernel so tem forward e em SM120 nao tem blocos esparsos.
  emulate  a mesma conta em PyTorch denso, mas so com as celulas que um kernel por blocos
           avalia (blocos cheios inteiros + blocos parciais com a mascara). Serve para testar
           os metadados dos blocos na CPU.

Uso (estatisticas de blocos de uma arvore; em CUDA, --bench mede o tempo de cada backend):
  tree_attention.py --tree ARVORE.json [--text-file ARQ | --ids ARQ] [--seq-len N] [--batch N]
                    [--block BQ BK] [--bench] [--heads H --kv-heads H --head-dim D]
Sem texto nem IDs, os tokens sao sorteados i.i.d. das contagens da arvore (simulacao).
"""
import argparse
import json
import math
import sys
import time
import warnings

import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention

FA4_REPO = "kernels-community/flash-attn4"
FA4_VERSION = 2
BACKENDS = ("flex", "fa4", "emulate")


class TreeLayout:
    """Ordem, intervalos e blocos de uma camada.

    query_node, key_node: (B, T) inteiros >= 0 (no do caminho do alvo e no do token de entrada).
    Para atencao causal comum, passe zeros nos dois (todos no mesmo no).

    Atributos (Tp = T arredondado para multiplo de mmc(BQ, BK)):
      q_order, k_order (B, Tp): posicao original de cada linha da ordem nova (preenchimento = 0)
      q_inverse (B, T): linha, na ordem nova, de cada posicao original
      lo, hi (B, Tp) int32: as chaves visiveis a consulta m sao [lo[m], hi[m]] e a chave 0
      block_mask: BlockMask (B, 1, Tp // BQ, Tp // BK) com blocos parciais e cheios
    """

    def __init__(self, query_node: torch.Tensor, key_node: torch.Tensor, block=(128, 128), backend=None):
        if query_node.dim() != 2 or query_node.shape != key_node.shape:
            raise ValueError("query_node e key_node precisam ter a mesma forma (B, T)")
        if query_node.numel() == 0:
            raise ValueError("sequencia vazia")
        if int(torch.minimum(query_node.min(), key_node.min())) < 0:
            raise ValueError("nos precisam ser >= 0")
        block_q, block_k = (int(b) for b in block)
        if block_q < 2 or block_k < 2:
            raise ValueError("blocos precisam ter ao menos 2 linhas")
        batch, length = query_node.shape
        step = math.lcm(block_q, block_k)
        padded = -(-length // step) * step
        device = query_node.device
        self.batch, self.length, self.padded = batch, length, padded
        self.block = (block_q, block_k)
        self.backend = backend

        position = torch.arange(length, device=device)
        top = int(torch.maximum(query_node.max(), key_node.max())) + 2
        filler = (top * length + torch.arange(padded - length, device=device)).expand(batch, -1)
        key_code = key_node.long() * length + position
        key_code[:, 0] = -1                               # a chave 0 vai para a frente e fica visivel a todos
        query_code = query_node.long() * length + position
        key_sorted, k_order = torch.cat([key_code, filler], 1).sort(dim=1)
        query_sorted, q_order = torch.cat([query_code, filler], 1).sort(dim=1)

        node = torch.div(query_sorted, length, rounding_mode="floor")
        lo = torch.searchsorted(key_sorted, node * length + 1)
        hi = torch.searchsorted(key_sorted, query_sorted, right=True) - 1
        lo[:, length:], hi[:, length:] = 1, 0             # consultas de preenchimento: so a chave 0
        q_order[:, length:], k_order[:, length:] = 0, 0   # preenchimento copia a posicao 0
        self.q_order, self.k_order = q_order, k_order
        self.q_inverse = q_order[:, :length].argsort(dim=1)
        self.k_inverse = k_order[:, :length].argsort(dim=1)
        self.lo = lo.to(torch.int32).contiguous()
        self.hi = hi.to(torch.int32).contiguous()

        partial, full = self._blocks(lo, hi)
        self.partial, self.full = partial, full
        lo32, hi32 = self.lo, self.hi

        def mask_mod(b, h, q_idx, kv_idx):
            return ((kv_idx >= lo32[b, q_idx]) & (kv_idx <= hi32[b, q_idx])) | (kv_idx == 0)

        self.mask_mod = mask_mod
        self.block_mask = BlockMask.from_kv_blocks(
            *_ordered(partial), *_ordered(full), BLOCK_SIZE=self.block, mask_mod=mask_mod,
            seq_lengths=(padded, padded))

    def _blocks(self, lo, hi):
        """Blocos (B, M, N) com alguma celula visivel (parciais) e com todas visiveis (cheios)."""
        block_q, block_k = self.block
        batch, padded = lo.shape
        start = torch.arange(0, padded, block_k, device=lo.device)
        end = start + block_k - 1
        lo, hi = lo[..., None], hi[..., None]
        touches = (lo <= end) & (hi >= start) & (lo <= hi)
        any_cell = touches.view(batch, padded // block_q, block_q, -1).any(2)
        any_cell[..., 0] = True                           # a chave 0 e visivel a todas as consultas
        covers = (lo <= start.clamp(min=1)) & (hi >= end)
        full = covers.view(batch, padded // block_q, block_q, -1).all(2)
        return any_cell & ~full, full

    # --- inspecao -------------------------------------------------------------------

    def sorted_mask(self) -> torch.Tensor:
        """(B, Tp, Tp): mascara na ordem nova, celula a celula."""
        key = torch.arange(self.padded, device=self.lo.device)
        lo, hi = self.lo[..., None].long(), self.hi[..., None].long()
        return ((key >= lo) & (key <= hi)) | (key == 0)

    def original_mask(self) -> torch.Tensor:
        """(B, T, T): a mesma mascara de volta na ordem original das posicoes."""
        mask = self.sorted_mask()
        rows = mask.gather(1, self.q_inverse[..., None].expand(-1, -1, self.padded))
        return rows.gather(2, self.k_inverse[:, None, :].expand(-1, self.length, -1))

    def kernel_mask(self) -> torch.Tensor:
        """(B, Tp, Tp): celulas que um kernel por blocos usa (cheios inteiros, parciais com a mascara)."""
        block_q, block_k = self.block

        def cells(blocks):
            return blocks.repeat_interleave(block_q, 1).repeat_interleave(block_k, 2)

        return cells(self.full) | (cells(self.partial) & self.sorted_mask())

    def stats(self) -> dict:
        """Blocos calculados contra os de uma atencao causal densa na ordem original."""
        block_q, block_k = self.block
        computed = int((self.partial | self.full)[:, : -(-self.length // block_q)].sum())
        rows = torch.arange(0, self.length, block_q)
        last = torch.clamp(rows + block_q, max=self.length) - 1
        causal = self.batch * int((last // block_k + 1).sum())
        visible = int(self.original_mask().sum())
        cells = self.batch * self.length * (self.length + 1) // 2
        return {"blocks": computed, "causal_blocks": causal, "block_fraction": computed / causal,
                "cells": visible, "causal_cells": cells, "cell_fraction": visible / cells}

    # --- execucao -------------------------------------------------------------------

    def attend(self, q, k, v, scaling):
        """q (B, H, T, dh), k e v (B, Hkv, T, dh) -> (B, T, H * dh), como smol_tree.attend."""
        if self.backend is None:
            raise ValueError("layout sem backend")
        return self.backend(q, k, v, self, scaling)

    def to_sorted(self, x, keys: bool):
        """(B, H, T, d) -> (B, H, Tp, d) na ordem nova (consultas ou chaves)."""
        order = self.k_order if keys else self.q_order
        return x.gather(2, order[:, None, :, None].expand(-1, x.shape[1], -1, x.shape[3]))

    def from_sorted(self, out):
        """(B, H, Tp, d) na ordem das consultas -> (B, T, H * d) na ordem original."""
        batch, heads, _, d_head = out.shape
        out = out.gather(2, self.q_inverse[:, None, :, None].expand(-1, heads, -1, d_head))
        return out.transpose(1, 2).reshape(batch, self.length, heads * d_head)


def _ordered(blocks):
    """(B, M, N) booleano -> (contagem (B, 1, M), indices (B, 1, M, N)) int32, os marcados primeiro."""
    counts = blocks.sum(-1, dtype=torch.int32)[:, None]
    indices = (~blocks).to(torch.uint8).argsort(dim=-1, stable=True).to(torch.int32)[:, None]
    return counts.contiguous(), indices.contiguous()


def _repeat_kv(x, heads):
    groups = heads // x.shape[1]
    return x if groups == 1 else x.repeat_interleave(groups, dim=1)


def masked_attention(q, k, v, mask, scaling):
    """Atencao densa na ordem dada: q (B, H, L, d), k e v (B, Hkv, L, d), mask (B, L, L)."""
    heads = q.shape[1]
    k, v = _repeat_kv(k, heads), _repeat_kv(v, heads)
    scores = (q @ k.transpose(-1, -2)) * scaling
    scores = scores.masked_fill(~mask[:, None], float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1).to(v.dtype)
    return probs @ v


class EmulatedBackend:
    """O que um kernel por blocos calcula, em PyTorch denso (O(T^2) de memoria; para testes)."""

    name = "emulate"
    block = (16, 16)

    def __init__(self, block=None):
        if block is not None:
            self.block = tuple(block)

    def __call__(self, q, k, v, layout, scaling):
        out = masked_attention(layout.to_sorted(q, False), layout.to_sorted(k, True),
                               layout.to_sorted(v, True), layout.kernel_mask(), scaling)
        return layout.from_sorted(out)


class FlexBackend:
    """FlexAttention do PyTorch com o BlockMask do layout (compilada quando os tensores estao em CUDA)."""

    name = "flex"
    block = (128, 128)

    def __init__(self, block=None, compile=None):
        if block is not None:
            self.block = tuple(block)
        self.compile = compile
        self._compiled = None

    def _function(self, device):
        use_compile = self.compile if self.compile is not None else device.type == "cuda"
        if not use_compile:
            return flex_attention
        if self._compiled is None:
            self._compiled = torch.compile(flex_attention, dynamic=False)
        return self._compiled

    def __call__(self, q, k, v, layout, scaling):
        function = self._function(q.device)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*flex_attention called without torch.compile.*")
            out = function(layout.to_sorted(q, False), layout.to_sorted(k, True), layout.to_sorted(v, True),
                           block_mask=layout.block_mask, scale=scaling, enable_gqa=q.shape[1] != k.shape[1])
        return layout.from_sorted(out)


def cute_tree_mask(kernel):
    """mask_mod CuTe para o FA4: a chave n e visivel a consulta m se lo[b, m] <= n <= hi[b, m] ou n == 0.

    Segue o padrao das mascaras com aux_tensors dos testes do proprio kernel (cute_document_mask)."""
    import cutlass
    import cutlass.cute as cute

    to_ssa = kernel.utils.scalar_to_ssa

    @cute.jit
    def tree_mask(batch, head, m_idx, n_idx, seqlen_info, aux_tensors):
        lo = to_ssa(aux_tensors[0][batch[0], m_idx[0]], cutlass.Int32)
        hi = to_ssa(aux_tensors[1][batch[0], m_idx[0]], cutlass.Int32)
        zero = to_ssa(0, cutlass.Int32)
        return ((n_idx >= lo) & (n_idx <= hi)) | (n_idx == zero)

    return tree_mask


def cuda_arch(device=None) -> int:
    major, minor = torch.cuda.get_device_capability(device)
    return major * 10 + minor


class HubFlashAttention4:
    """FlashAttention-4 do Kernel Hub (kernels-community/flash-attn4) com mask_mod e blocos esparsos.

    `kernel` e o modulo devolvido por kernels.get_kernel (carregado na primeira chamada se
    omitido); `arch` (ex.: 90, 100) fixa o tamanho de bloco sem consultar a GPU; `mask_mod`
    substitui o de cute_tree_mask (precisa ler aux_tensors = [lo, hi] com o mesmo sentido)."""

    name = "fa4"

    def __init__(self, kernel=None, arch: int | None = None, repo_id: str = FA4_REPO, version: int = FA4_VERSION,
                 mask_mod=None):
        self.kernel, self.arch, self.repo_id, self.version = kernel, arch, repo_id, version
        self._mask_mod = mask_mod

    def load(self):
        if self.kernel is None:
            from kernels import get_kernel

            self.kernel = get_kernel(self.repo_id, version=self.version)
        return self.kernel

    def _family(self) -> int:
        return (self.arch if self.arch is not None else cuda_arch()) // 10

    @property
    def block(self):
        """(BQ, BK) dos metadados, iguais aos blocos do kernel: 2 x 128 consultas em SM100/SM110
        (q_stage = 2) e 64 chaves em SM8x (tile_n do forward SM80)."""
        family = self._family()
        if family in (10, 11):
            return (256, 128)
        return (128, 64) if family == 8 else (128, 128)

    def _check(self, q, k, v):
        family = self._family()
        if family == 12:
            raise ValueError("o FA4 nao tem blocos esparsos em SM12x (RTX 50); use --attention flex")
        if family == 8 and torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
            raise ValueError("o FA4 so tem forward em SM8x (A100, RTX 30/40); para treinar use --attention flex")
        if q.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"o FA4 so aceita float16/bfloat16, nao {q.dtype} (use --dtype bf16)")

    def mask_mod(self):
        if self._mask_mod is None:
            self._mask_mod = cute_tree_mask(self.load())
        return self._mask_mod

    def __call__(self, q, k, v, layout, scaling):
        self._check(q, k, v)
        kernel = self.load()
        if tuple(layout.block) != tuple(self.block):
            raise ValueError(f"layout com blocos {layout.block}; o FA4 nesta GPU pede {self.block}")

        def bshd(x, keys):
            return layout.to_sorted(x, keys).transpose(1, 2).contiguous()

        lo, hi = layout.lo, layout.hi
        lo.__leading_dim__ = hi.__leading_dim__ = 1
        sparse = kernel.block_sparsity.BlockSparseTensorsTorch
        mask = layout.block_mask
        forward = sparse(mask_block_cnt=mask.kv_num_blocks, mask_block_idx=mask.kv_indices,
                         full_block_cnt=mask.full_kv_num_blocks, full_block_idx=mask.full_kv_indices,
                         block_size=layout.block)
        backward = sparse(mask_block_cnt=mask.q_num_blocks, mask_block_idx=mask.q_indices,
                          full_block_cnt=mask.full_q_num_blocks, full_block_idx=mask.full_q_indices,
                          block_size=layout.block)
        out, _ = kernel.flash_attn_func(bshd(q, False), bshd(k, True), bshd(v, True), softmax_scale=scaling,
                                        causal=False, mask_mod=self.mask_mod(), aux_tensors=[lo, hi],
                                        block_sparse_tensors=forward, block_sparse_tensors_bwd=backward)
        return layout.from_sorted(out.transpose(1, 2))


def make_backend(name: str, **options):
    if name == "flex":
        return FlexBackend(**options)
    if name == "fa4":
        return HubFlashAttention4(**options)
    if name == "emulate":
        return EmulatedBackend(**options)
    raise ValueError(f"backend desconhecido: {name} (opcoes: {', '.join(BACKENDS)})")


# --- linha de comando: estatisticas e tempo ----------------------------------------------

def _tree_nodes(tree: dict):
    import tree_lm

    return tree_lm.TreeSpec(tree["codes"])


def _sample_tokens(counts, batch, length, generator):
    weights = torch.tensor([max(int(c), 0) for c in counts], dtype=torch.float64)
    if weights.sum() == 0:
        raise ValueError("a arvore nao tem contagens")
    return torch.multinomial(weights, batch * (length + 1), replacement=True, generator=generator).view(batch, length + 1)


def _bench(function, repeat=10):
    for _ in range(2):
        function()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeat):
        function()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeat * 1e3


def main(argv=None):
    parser = argparse.ArgumentParser(prog="tree_attention.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("--tree", required=True, help="arvore gerada por build_tree.py ou count_shards.py")
    parser.add_argument("--ids", default=None, help="arquivo com IDs de tokens (espacos ou virgulas)")
    parser.add_argument("--text-file", default=None, help="texto, tokenizado com o tokenizador gravado na arvore")
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--block", type=int, nargs=2, default=(128, 128), metavar=("BQ", "BK"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bench", action="store_true", help="mede SDPA causal densa, flex e fa4 (precisa de CUDA)")
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=128)
    args = parser.parse_args(argv)
    if args.seq_len < 2 or args.batch < 1:
        parser.error("--seq-len precisa ser >= 2 e --batch >= 1")

    import build_tree

    tree = build_tree.load_tree(args.tree)
    spec = _tree_nodes(tree)
    generator = torch.Generator().manual_seed(args.seed)
    if args.ids or args.text_file:
        import attention_matrix

        if args.ids:
            with open(args.ids, encoding="utf-8") as handle:
                ids = attention_matrix.read_ids(handle.read())
            source = f"IDs de {args.ids}"
        else:
            tokenizer = attention_matrix.load_tokenizer(tree.get("tokenizer") or "")
            with open(args.text_file, encoding="utf-8") as handle:
                ids = attention_matrix.encode_text(tokenizer, handle.read())
            source = f"texto de {args.text_file}"
        if len(ids) < args.seq_len + 1:
            parser.error(f"a sequencia tem {len(ids)} tokens; precisa de {args.seq_len + 1}")
        if max(ids) >= spec.vocab:
            parser.error(f"ID {max(ids)} fora do vocabulario da arvore (V={spec.vocab})")
        sequence = torch.tensor(ids[: args.seq_len + 1])[None].expand(args.batch, -1)
    else:
        sequence = _sample_tokens(tree["counts"], args.batch, args.seq_len, generator)
        source = "simulacao: tokens i.i.d. das contagens da arvore"
    tokens, targets = sequence[:, :-1], sequence[:, 1:]

    report = {"tree": args.tree, "source": source, "seq_len": args.seq_len, "batch": args.batch,
              "block": list(args.block), "depth": spec.layers, "layers": []}
    for layer in range(1, spec.layers + 1):
        layout = TreeLayout(spec.anc[targets, layer], spec.anc[tokens, layer], tuple(args.block))
        stats = layout.stats()
        report["layers"].append({"layer": layer, **{k: round(v, 4) if isinstance(v, float) else v
                                                     for k, v in stats.items()}})
    computed = sum(entry["blocks"] for entry in report["layers"])
    causal = sum(entry["causal_blocks"] for entry in report["layers"])
    report["block_fraction"] = round(computed / causal, 4)

    if args.bench:
        if not torch.cuda.is_available():
            parser.error("--bench precisa de CUDA")
        report["bench_ms"] = _run_bench(args, spec, tokens.cuda(), targets.cuda())
    json.dump(report, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


def _run_bench(args, spec, tokens, targets):
    """Tempo medio (ms) de forward+backward por camada, somado sobre as camadas da arvore."""
    import torch.nn.functional as F

    batch, length = tokens.shape
    shape_q = (batch, args.heads, length, args.head_dim)
    shape_k = (batch, args.kv_heads, length, args.head_dim)
    q = torch.randn(shape_q, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(shape_k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(shape_k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    scaling = args.head_dim ** -0.5
    results = {}

    def dense():
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scaling, enable_gqa=True)
        out.sum().backward()

    results["sdpa_causal_per_layer"] = round(_bench(dense), 3)
    backends = [FlexBackend()]
    try:
        fa4 = HubFlashAttention4()
        fa4.load()
        backends.append(fa4)
    except Exception as exc:                                   # kernels ausente, Hub fora, GPU sem suporte
        results["fa4_error"] = f"{type(exc).__name__}: {exc}"
    anc = spec.anc.cuda()
    for backend in backends:
        total = 0.0
        try:
            for layer in range(1, spec.layers + 1):
                layout = TreeLayout(anc[targets, layer], anc[tokens, layer], backend.block, backend)
                total += _bench(lambda: layout.attend(q, k, v, scaling).sum().backward(), repeat=3)
            results[f"{backend.name}_all_layers"] = round(total, 3)
        except Exception as exc:
            results[f"{backend.name}_error"] = f"{type(exc).__name__}: {exc}"
    results["sdpa_causal_all_layers"] = round(results["sdpa_causal_per_layer"] * spec.layers, 3)
    return results


if __name__ == "__main__":
    sys.exit(main())
