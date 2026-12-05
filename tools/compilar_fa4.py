#!/usr/bin/env python3
"""
compilar_fa4 - compila, sem GPU, o FlashAttention-4 do Kernel Hub com o mask_mod da arvore.

Monta um layout real (tree_attention.TreeLayout, arvore aleatoria, 2 x 600 tokens, a
camada 4) e chama o forward e o backward internos do flash-attn4 em FakeTensorMode: os
tensores so tem forma e tipo, entao nada executa, mas o cute.compile gera o kernel com o
mask_mod de tree_attention.cute_tree_mask, os aux_tensors lo/hi e os blocos esparsos. Um
erro no mask_mod ou nos metadados aparece aqui. Com --quebrada, compila uma mascara que
le um aux_tensor inexistente, que precisa falhar (prova de que o mask_mod entra no kernel).

Preparacao (o codigo do kernel vem do repositorio de onde sai a versao 2 do Hub):
  pip install nvidia-cutlass-dsl "apache-tvm-ffi>=0.1.11" einops   # ou --target DIR e --deps DIR
  git clone --depth 1 --filter=blob:none --sparse https://github.com/huggingface/kernels-community
  git -C kernels-community sparse-checkout set flash-attn4

Uso:
  python tools/compilar_fa4.py --fonte kernels-community/flash-attn4/torch-ext [--arch 80|90|100]
                               [--deps DIR] [--quebrada]

Resultado neste repositorio (commit 4003e9f do kernels-community, nvidia-cutlass-dsl 4.9.0):
SM90 compila forward e backward; SM80 compila o forward e o backward e recusado pelo
proprio kernel (so existe de SM90 em diante); SM100 pede o driver da NVIDIA para compilar.
"""
import argparse
import os
import sys
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="compilar_fa4.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("--fonte", required=True, help="pasta que contem o pacote flash_attn4 (flash-attn4/torch-ext)")
    parser.add_argument("--arch", type=int, choices=(80, 90, 100), default=90)
    parser.add_argument("--deps", default=None, help="pasta de um pip install --target com cutlass-dsl, tvm-ffi e einops")
    parser.add_argument("--quebrada", action="store_true", help="controle: mascara que precisa falhar na compilacao")
    args = parser.parse_args(argv)

    os.environ["FLASH_ATTENTION_ARCH"] = f"sm_{args.arch}"
    os.environ["CUTE_DSL_ARCH"] = f"sm_{args.arch}a" if args.arch >= 90 else f"sm_{args.arch}"
    os.environ["FLASH_ATTENTION_NUM_SMS"] = "132" if args.arch == 90 else "148"
    sys.path[:0] = [p for p in (args.deps, str(Path(args.fonte).resolve()), str(REPO)) if p]
    import nvidia_cutlass_dsl

    packages = os.path.join(nvidia_cutlass_dsl.__path__[0], "dsl_packages")
    if os.path.isdir(packages) and packages not in sys.path:   # o .pth do pacote nao roda fora do site-packages
        sys.path.insert(0, packages)
    import einops

    stub = types.ModuleType("kernels")                        # o kernel pede o einops ao `kernels`; aqui vem do pip
    stub.get_kernel_dep = lambda repo_id: einops
    sys.modules.setdefault("kernels", stub)

    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    import flash_attn4
    from flash_attn4 import interface

    import tree_attention as ta
    import tree_lm

    generator = torch.Generator().manual_seed(0)
    counts = (torch.randint(0, 50, (300,), generator=generator) ** 2).tolist()
    spec = tree_lm.TreeSpec.from_counts(counts)
    sequence = torch.multinomial(torch.tensor([c + 1.0 for c in counts]), 2 * 601, replacement=True,
                                 generator=generator).view(2, 601)
    tokens, targets = sequence[:, :-1], sequence[:, 1:]
    backend = ta.HubFlashAttention4(kernel=flash_attn4, arch=args.arch)
    layout = ta.TreeLayout(spec.anc[targets, 4], spec.anc[tokens, 4], backend.block, backend)
    mask_mod = backend.mask_mod()
    if args.quebrada:
        import cutlass
        import cutlass.cute as cute

        @cute.jit
        def mask_mod(batch, head, m_idx, n_idx, seqlen_info, aux_tensors):
            wrong = flash_attn4.utils.scalar_to_ssa(aux_tensors[2][batch[0], m_idx[0]], cutlass.Int32)
            return n_idx >= wrong

    print(f"arch {args.arch}: blocos {layout.block}, Tp {layout.padded}, {int(layout.partial.sum())} parciais, "
          f"{int(layout.full.sum())} cheios{' (mascara quebrada de proposito)' if args.quebrada else ''}", flush=True)

    batch, padded, heads, kv_heads, d_head = layout.batch, layout.padded, 16, 4, 128
    sparse = flash_attn4.block_sparsity.BlockSparseTensorsTorch
    with FakeTensorMode():
        def cuda(t):
            return torch.empty(t.shape, dtype=t.dtype, device="cuda")

        q = torch.empty(batch, padded, heads, d_head, dtype=torch.bfloat16, device="cuda")
        k = torch.empty(batch, padded, kv_heads, d_head, dtype=torch.bfloat16, device="cuda")
        v = torch.empty_like(k)
        lo, hi = cuda(layout.lo), cuda(layout.hi)
        lo.__leading_dim__ = hi.__leading_dim__ = 1
        m = layout.block_mask
        forward = sparse(mask_block_cnt=cuda(m.kv_num_blocks), mask_block_idx=cuda(m.kv_indices),
                         full_block_cnt=cuda(m.full_kv_num_blocks), full_block_idx=cuda(m.full_kv_indices),
                         block_size=layout.block)
        backward = sparse(mask_block_cnt=cuda(m.q_num_blocks), mask_block_idx=cuda(m.q_indices),
                          full_block_cnt=cuda(m.full_q_num_blocks), full_block_idx=cuda(m.full_q_indices),
                          block_size=layout.block)
        start = time.time()
        out, lse, *_ = interface._flash_attn_fwd(q, k, v, softmax_scale=d_head ** -0.5, causal=False,
                                                 mask_mod=mask_mod, aux_tensors=[lo, hi],
                                                 block_sparse_tensors=forward, return_lse=True)
        print(f"forward compilado em {time.time() - start:.1f} s: out {tuple(out.shape)}, lse {tuple(lse.shape)}", flush=True)
        if args.arch < 90:
            print("backward: o flash-attn4 so tem backward de SM90 em diante")
            return 0
        start = time.time()
        grads = interface._flash_attn_bwd(q, k, v, out, torch.empty_like(out), lse, d_head ** -0.5, False, 0.0,
                                          mask_mod=mask_mod, aux_tensors=[lo, hi], block_sparse_tensors=backward)
        print(f"backward compilado em {time.time() - start:.1f} s: " + ", ".join(str(tuple(g.shape)) for g in grads[:3]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
