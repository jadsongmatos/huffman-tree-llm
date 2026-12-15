#!/usr/bin/env python3
"""
train_smol_tree_full - treino completo (todos os pesos, sem LoRA) do SmolLM3 modificado.

A ARVORE MANDA NO MODELO, nunca o contrario: o codigo de Huffman puro do vocabulario (so
frequencias do dataset, sem suavizacao nem ajuste) define a profundidade D, e o modelo tem D
camadas, a camada k+1 no nivel k da arvore, com a atencao cada vez mais seletiva (so le as
chaves da subarvore do caminho ja decidido). O modelo e o SmolTreeFull: a arquitetura do
SmolLM3 (GQA, NoPE, RoPE, SwiGLU) com dois modulos REAIS de pesos por camada (escolhidos por
token pelo caminho), cabeca hierarquica sobre o vocabulario inteiro (sem LM head) e um bit
emitido por camada. Inicializa copiando pesos pre-treinados (cada camada nova copia uma
camada da base, por `layer_map`; os dois modulos comecam iguais) ou, com --from-scratch,
do zero com a config da base redimensionada para D camadas.

Fluxo: carrega a base, mede a perplexidade dela no conjunto de validacao, tokeniza o corpus
(FineWeb2-HQ por streaming ou arquivo local), obtem a arvore (de --tree, gerada por
build_tree.py, ou contando as frequencias do corpus de treino), deriva o modelo dela e
treina todos os parametros. A comparacao que importa e `val_ppl` do modelo da arvore contra
`baseline_ppl` da base: ambos sao o log-verossimilhanca exato do token.

Corpus grande: --shards le os shards .u32 do tokenizar_shards.py (a mesma lista que o
count_shards.py contou para a --tree) por memmap, sem tokenizar nada na partida, e treina em
janelas SEM reposicao (dados_shards.py): cada janela uma vez por epoca, numa ordem fixada pela
--seed. A posicao no fluxo vai no checkpoint, entao a retomada usa as janelas seguintes. A
validacao vem de --val-shard, um shard que ficou fora da arvore e do treino.

--schedule wsd mantem a LR constante depois do aquecimento e so a derruba nos ultimos
--decay-frac passos: um checkpoint da parte constante pode continuar com um --steps maior sem
mudar nada do que ja foi treinado. O cosine padrao cai ao longo do treino inteiro.

Uso:
  train_smol_tree_full.py [-m MODELO] [-c CONFIG] [--text-file ARQ] [--tree ARVORE.json]
                          [--shards LISTA --val-shard ARQ.u32]
                          [--out-dir DIR] [--steps N] [--batch N] [--accum N] [--seq-len N] [--lr X]
                          [--schedule cosine|wsd] [--decay-frac X] [--save-every N] [--snapshot-every N]
                          [--from-scratch] [--no-restrict] [--emit even|end]
                          [--grad-checkpoint] [--dtype fp32|bf16] [--attention dense|flex|fa4]

--attention escolhe quem calcula a atencao restrita (tree_attention.py): "dense" e a mascara
(B, T, T), a referencia; "flex" e a FlexAttention do PyTorch com blocos esparsos (CUDA, SM80+);
"fa4" e o FlashAttention-4 do Kernel Hub (kernels-community/flash-attn4, `pip install kernels
nvidia-cutlass-dsl "apache-tvm-ffi>=0.1.11"`), que treina em SM90/SM100 e pede --dtype bf16.

Saida: uma linha JSON por registro em stdout (cabecalho, avaliacao inicial e uma por
`--eval-every`, com os tokens ja treinados e os tokens/s desde a avaliacao anterior); em
--out-dir: model.pt (state_dict inteiro), tree.json e codes.json, checkpoint.pt (--save-every:
modelo, otimizadores e posicao nos dados) e pesos_passoNNNNNNN.pt (--snapshot-every: so os pesos).

Otimizador: Muon (torch.optim.Muon) nas matrizes das camadas, os pesos dos ModuleLinear, com
cada modulo ortogonalizado como matriz propria; AdamW no resto (embedding, cabeca hierarquica,
vieses e ganhos das normas), que o Muon nao trata. Com adjust_lr_fn="match_rms_adamw" o passo do
Muon tem o RMS do AdamW, entao --lr e --weight-decay valem o mesmo para os dois.

Memoria (medida com a arvore do FineWeb2-HQ inteiro, D = 34: 5,76 B de parametros, 5,23 B deles
no Muon; bf16, --grad-checkpoint): ~33 GiB de estado (pesos e gradientes, o buffer do Muon e os
dois do AdamW) e pico de 34-47 GiB com micro-lotes de 4 a 16 x 1024 tokens. Em fp32 seriam ~12
bytes/parametro nas camadas e ~16 no resto, fora de uma GPU de 80 GB sem sharding (nao incluido).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

import build_tree
import count_shards
import dados_shards
import finetune_smol_tree as ft
import smol_tree
import tree_lm


class PerModuleMuon(torch.optim.Muon):
    """torch.optim.Muon para pesos (..., A, B), como os do ModuleLinear: (modulos, d_in, d_out).

    Cada modulo roda em tokens disjuntos e e uma matriz independente, entao e ortogonalizado
    sozinho; ortogonalizar o bloco (modulos * d_in, d_out) misturaria os gradientes dos dois.
    A conta e a do torch.optim.Muon (o `step` e herdado), que recebe uma vista 2D por matriz do
    parametro, do gradiente e do buffer de momento. O construtor dele recusa p.ndim != 2."""

    def __init__(self, params, **options):
        defaults = torch.optim.Muon([torch.zeros(1, 1)], **options).defaults   # valida as opcoes como o Muon
        torch.optim.Optimizer.__init__(self, params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim < 2:
                    raise ValueError(f"o Muon so trata matrizes; parametro com forma {tuple(p.shape)}")

    def _init_group(self, group, params_with_grad, grads, muon_momentum_bufs):
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p.grad, memory_format=torch.preserve_format)
            # view, nunca reshape: a conta escreve no lugar, e uma copia perderia a atualizacao
            for matrices, tensor in ((params_with_grad, p), (grads, p.grad), (muon_momentum_bufs, state["momentum_buffer"])):
                matrices.extend(tensor.view(-1, *tensor.shape[-2:]).unbind(0))
        return False                                   # has_complex


def make_optimizers(model, lr: float, weight_decay: float) -> list[torch.optim.Optimizer]:
    """Muon nas matrizes das camadas (os ModuleLinear) e AdamW no resto: o embedding (que tambem
    e o unembedding), os vetores da cabeca hierarquica, os vieses e os ganhos das normas."""
    hidden = [module.weight for module in model.modules() if isinstance(module, tree_lm.ModuleLinear)]
    in_muon = {id(p) for p in hidden}
    rest = [p for p in model.parameters() if id(p) not in in_muon]
    muon = PerModuleMuon(hidden, lr=lr, weight_decay=weight_decay, adjust_lr_fn="match_rms_adamw")
    adamw = torch.optim.AdamW([{"params": [p for p in rest if p.ndim >= 2], "weight_decay": weight_decay},
                               {"params": [p for p in rest if p.ndim < 2], "weight_decay": 0.0}],
                              lr=lr, betas=(0.9, 0.95))
    return [muon, adamw]


def lr_scale(step: int, steps: int, warmup: int, min_lr_ratio: float, schedule: str = "cosine",
             decay_frac: float = 0.2) -> float:
    """Fator da LR no passo `step` (1..steps), depois de um aquecimento linear de `warmup` passos.

    cosine: cai em cosseno de 1 ate min_lr_ratio ao longo do treino inteiro.
    wsd: fica em 1 e so nos ultimos round(decay_frac * steps) passos desce em reta ate min_lr_ratio.
    No wsd o total so decide onde a queda comeca: ate ali, um --steps maior da os mesmos fatores."""
    warm = min(1.0, step / max(warmup, 1))
    if schedule == "cosine":
        progress = step / max(steps, 1)
        return warm * (min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))
    decay = round(decay_frac * steps)
    start = steps - decay
    if decay == 0 or step <= start:
        return warm
    return warm * (1 - (1 - min_lr_ratio) * (step - start) / decay)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="train_smol_tree_full.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("-m", "--model", default=ft.DEFAULT_MODEL)
    parser.add_argument("-c", "--config", default="por_Latn", help="config do FineWeb2-HQ")
    parser.add_argument("--text-file", default=None, help="corpus local (documentos separados por linha em branco)")
    parser.add_argument("--shards", default=None,
                        help="lista de shards .u32 do tokenizar_shards.py, um por linha (a mesma do count_shards.py): treina "
                             "neles em janelas sem reposicao, sem tokenizar nada; pede --tree e --val-shard")
    parser.add_argument("--val-shard", default=None, help="shard .u32 de validacao, fora da arvore e do treino (com --shards)")
    parser.add_argument("--tree", default=None, help="arvore gerada por build_tree.py (padrao: conta as frequencias do corpus de treino)")
    parser.add_argument("--out-dir", default="smol_tree_full_out")
    parser.add_argument("--max-docs", type=int, default=5000)
    parser.add_argument("--max-chars", type=int, default=4000)
    parser.add_argument("--val-docs", type=int, default=100,
                        help="documentos de validacao, tirados do fim do corpus; 0 = memorizacao: treina em todos e "
                             "avalia no proprio treino, em janelas espalhadas pelo corpus inteiro")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--accum", type=int, default=1, help="micro-lotes por passo do otimizador")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--schedule", choices=("cosine", "wsd"), default="cosine",
                        help="cosine: cai ao longo do treino inteiro; wsd: constante, caindo so nos ultimos --decay-frac passos")
    parser.add_argument("--decay-frac", type=float, default=0.2, help="fracao final dos passos em que o wsd desce ate --min-lr-ratio")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32", help="tipo dos parametros treinaveis")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--emit", choices=("even", "end"), default="even")
    parser.add_argument("--no-restrict", action="store_true", help="ablacao: atencao sem restricao pelo caminho")
    parser.add_argument("--from-scratch", action="store_true", help="pesos aleatorios (a base so fornece config, tokenizer e a referencia)")
    parser.add_argument("--grad-checkpoint", action="store_true", help="recomputa as camadas no backward (menos memoria)")
    parser.add_argument("--attention", choices=("dense", "flex", "fa4"), default="dense",
                        help="dense: mascara (B,T,T); flex: FlexAttention com blocos esparsos; fa4: FlashAttention-4 do Kernel Hub")
    parser.add_argument("--save-every", type=int, default=0, help="grava checkpoint.pt a cada N passos (0 = so ao final)")
    parser.add_argument("--snapshot-every", type=int, default=0,
                        help="grava so os pesos em pesos_passoNNNNNNN.pt a cada N passos, sem apagar os anteriores (0 = nunca)")
    parser.add_argument("--resume", action="store_true", help="retoma de --out-dir/checkpoint.pt (modelo, otimizador, dados)")
    parser.add_argument("--stop-at", type=int, default=0, help="para (gravando o checkpoint) ao chegar a este passo; --steps continua a ser o total")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if args.steps < 0 or args.seq_len < 2 or args.batch < 1 or args.accum < 1 or args.val_docs < 0:
        ft.die("--steps, --seq-len, --batch, --accum e --val-docs invalidos", 2)
    if args.attention == "fa4" and args.dtype != "bf16":
        ft.die("--attention fa4 pede --dtype bf16 (o kernel so aceita float16/bfloat16)", 2)
    if args.shards and not (args.tree and args.val_shard):
        ft.die("--shards pede --tree (do count_shards.py, sobre a mesma lista) e --val-shard", 2)
    if args.shards and args.text_file:
        ft.die("use --shards ou --text-file, nao os dois", 2)
    if args.val_shard and not args.shards:
        ft.die("--val-shard so vale com --shards", 2)
    if not 0 <= args.decay_frac <= 1 or args.snapshot_every < 0:
        ft.die("--decay-frac precisa estar entre 0 e 1, e --snapshot-every ser >= 0", 2)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    if args.attention != "dense" and not str(device).startswith("cuda"):
        ft.die(f"--attention {args.attention} precisa de CUDA (na CPU a FlexAttention nao tem backward)", 2)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    vocab, n_layers = base.config.vocab_size, base.config.num_hidden_layers

    source = None                  # com --shards: as janelas de treino, lidas sem reposicao dos .u32
    if args.shards:
        try:
            source = dados_shards.JanelasSemReposicao(count_shards.read_list(args.shards), args.seq_len, args.seed)
            windows = dados_shards.janelas_de_validacao(args.val_shard, args.seq_len, args.batch, device)
            train_tokens, val_tokens = source.tokens, len(dados_shards.abrir(args.val_shard))
        except (OSError, ValueError) as error:
            ft.die(f"--shards: {error}", 1)
        memorize = False
    else:
        texts = ft.load_texts(args)
        if len(texts) <= args.val_docs:
            ft.die(f"poucos documentos ({len(texts)}) para --val-docs {args.val_docs}", 1)
        memorize = args.val_docs == 0
        train = torch.tensor(ft.tokenize(tokenizer, texts if memorize else texts[:-args.val_docs]), dtype=torch.long)
        val = train if memorize else torch.tensor(ft.tokenize(tokenizer, texts[-args.val_docs:]), dtype=torch.long)
        if train.numel() <= args.seq_len + 1:
            ft.die("o corpus de treino e menor que uma janela", 1)
        windows = ft.eval_windows(val, args.seq_len, args.batch, device, spread=memorize)
        train_tokens, val_tokens = train.numel(), val.numel()
    baseline = ft.evaluate(base, windows, flat=True)

    # a arvore vem so das frequencias do dataset (Huffman puro) e decide as camadas do modelo
    if args.tree:
        tree = build_tree.load_tree(args.tree)
        if tree["vocab"] != vocab:
            ft.die(f"a arvore tem {tree['vocab']} IDs e o modelo tem {vocab}", 1)
    else:
        if int(train.max()) >= vocab:
            ft.die(f"o tokenizer produziu IDs fora do vocabulario do modelo ({vocab})", 1)
        tree = build_tree.build(torch.bincount(train, minlength=vocab).tolist())
    codes, counts = tree["codes"], tree["counts"]
    spec = tree_lm.TreeSpec(codes)
    base = base.to("cpu")
    if args.from_scratch:
        model = smol_tree.SmolTreeFull(smol_tree.config_for_layers(base.config, spec.layers), spec,
                                       restrict=not args.no_restrict, emit=args.emit, dtype=dtype)
        model.init_prior(counts)
    else:
        model = smol_tree.SmolTreeFull.from_base(base, spec, restrict=not args.no_restrict, emit=args.emit,
                                                 dtype=dtype, n_layers=spec.layers)
        model.init_head(counts)
    del base
    model.grad_checkpoint = args.grad_checkpoint
    model.set_attention(args.attention)
    model.to(device)

    total = sum(counts)
    mean_len = sum(c * len(code) for c, code in zip(counts, codes)) / total
    params = sum(p.numel() for p in model.parameters())
    print(json.dumps({"model": args.model, "from_scratch": args.from_scratch, "base_layers": n_layers, "layers": model.n_layers,
                      "vocab": vocab, "tree_depth": spec.layers, "tree_source": "file" if args.tree else "corpus",
                      "layer_map": None if args.from_scratch or model.layer_map == list(range(model.n_layers)) else model.layer_map,
                      "mean_code_len_bits": round(mean_len, 3),
                      "emit_layers": model.schedule.emit, "emit": args.emit, "restrict": not args.no_restrict,
                      "params": params, "trainable_params": sum(p.numel() for p in model.trainable_parameters()),
                      "muon_params": sum(m.weight.numel() for m in model.modules() if isinstance(m, tree_lm.ModuleLinear)),
                      "dtype": args.dtype, "attention": args.attention,
                      "data": "shards" if source else "text", "memorize": memorize,
                      "train_tokens": train_tokens, "val_tokens": val_tokens,
                      "windows_per_epoch": source.por_epoca if source else None, "schedule": args.schedule,
                      "baseline_nll": round(baseline, 4), "baseline_ppl": round(math.exp(baseline), 3)}), flush=True)

    start = time.time()
    tokens_per_step = args.batch * args.accum * args.seq_len
    clock = {}                     # inicio do trecho medido por tok_s: hora e tokens ja treinados

    def report(step: int, loss=None):
        now = time.time()          # antes da avaliacao: tok_s mede so o treino (e os checkpoints)
        nll = ft.evaluate(model, windows, flat=False)
        record = {"step": step, "val_nll": round(nll, 4), "val_ppl": round(math.exp(min(nll, 50)), 3),
                  "seconds": round(time.time() - start, 1)}
        if loss is not None:
            record["train_loss"] = round(loss, 4)
            record["tokens"] = step * tokens_per_step
            record["tok_s"] = round((record["tokens"] - clock["tokens"]) / max(now - clock["time"], 1e-9))
            clock.update(time=time.time(), tokens=record["tokens"])
        print(json.dumps(record), flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # a arvore vai para o disco antes do treino: um checkpoint.pt do meio do treino ja e avaliavel
    (out_dir / "tree.json").write_text(json.dumps(tree, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (out_dir / "codes.json").write_text(json.dumps({"model": args.model, "depth": spec.layers, "codes": codes}),
                                        encoding="utf-8")
    checkpoint_path = out_dir / "checkpoint.pt"
    resuming = args.resume and checkpoint_path.exists()
    if not resuming:
        report(0)
    optimizers = make_optimizers(model, args.lr, args.weight_decay)
    generator = torch.Generator().manual_seed(args.seed)
    first_step = 1
    used = 0                       # janelas do --shards ja treinadas: o estado dos dados com --shards
    if resuming:
        state = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(state["model"], strict=False)       # strict=False: buffers nao persistentes ficam de fora
        for optimizer, optimizer_state in zip(optimizers, state["optimizers"], strict=True):
            optimizer.load_state_dict(optimizer_state)
        generator.set_state(state["generator"])
        used = state.get("windows", 0)
        first_step = state["step"] + 1
        model.to(device)

    def save_atomic(payload, path: Path) -> None:
        partial = path.with_name(path.name + ".tmp")
        torch.save(payload, partial)
        partial.replace(path)              # atomico: um corte no meio da gravacao preserva o arquivo anterior

    def weights() -> dict:
        return {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}

    def save_checkpoint(step: int) -> None:
        save_atomic({"step": step, "model": weights(), "optimizers": [optimizer.state_dict() for optimizer in optimizers],
                     "generator": generator.get_state(), "windows": used}, checkpoint_path)

    loss_value = None
    clock.update(time=time.time(), tokens=(first_step - 1) * tokens_per_step)
    for step in range(first_step, args.steps + 1):
        scale = lr_scale(step, args.steps, args.warmup, args.min_lr_ratio, args.schedule, args.decay_frac)
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                group["lr"] = args.lr * scale
            optimizer.zero_grad()
        loss_value = 0.0
        for _ in range(args.accum):
            if source is not None:
                tokens, targets = source.lote(used, args.batch, device)
                used += args.batch
            else:
                tokens, targets = ft.sample_batch(train, args.batch, args.seq_len, generator, device)
            loss = model.loss(tokens, targets) / args.accum
            loss.backward()
            loss_value += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for optimizer in optimizers:
            optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            report(step, loss_value)
        if (args.save_every and step % args.save_every == 0) or step == args.stop_at:
            save_checkpoint(step)
        if args.snapshot_every and step % args.snapshot_every == 0:
            save_atomic(weights(), out_dir / f"pesos_passo{step:07d}.pt")
        if step == args.stop_at:
            return 0

    save_atomic(weights(), out_dir / "model.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
