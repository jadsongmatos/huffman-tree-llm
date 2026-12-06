#!/usr/bin/env python3
"""
finetune_smol_tree - ajusta um SmolLM3 pre-treinado ao desenho de arvore de Huffman.

Fluxo: carrega a base (congelada), tokeniza o corpus (FineWeb2-HQ por streaming ou um
arquivo local), conta a frequencia de cada ID de token, monta o codigo de Huffman do
vocabulario inteiro com a menor suavizacao aditiva que caiba no numero de camadas,
mede a perplexidade da base no conjunto de validacao, inicializa a cabeca hierarquica
a partir do unembedding e treina so os adaptadores LoRA por caminho, a cabeca e as
normas de emissao. A comparacao que importa e `val_ppl` da arvore contra
`baseline_ppl` da base: ambos sao o log-verossimilhanca exato do token.

Uso:
  finetune_smol_tree.py [-m MODELO] [-c CONFIG] [--text-file ARQ] [--out-dir DIR]
                        [--max-docs N] [--val-docs N] [--seq-len N] [--batch N]
                        [--steps N] [--lr X] [--rank N] [--depth-limit N]
                        [--no-restrict] [--freeze-head]

Saida: uma linha JSON por registro em stdout (cabecalho, avaliacao inicial e uma por
`--eval-every`). Em --out-dir: adapter.pt (parametros treinaveis) e codes.json.
Exige GPU para o 3B (bf16: base ~6 GB + cabeca e estados do otimizador ~5 GB).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import smol_tree
import token_partition
import tree_lm

DEFAULT_MODEL = "HuggingFaceTB/SmolLM3-3B-Base"


def die(message: str, code: int = 1):
    sys.stderr.write(f"finetune_smol_tree.py: {message}\n")
    sys.exit(code)


def load_texts(args) -> list[str]:
    """Documentos de treino e validacao: arquivo local (separado por linha em branco) ou streaming."""
    if args.text_file:
        raw = Path(args.text_file).read_text(encoding="utf-8")
        docs = [doc.strip()[:args.max_chars] if args.max_chars > 0 else doc.strip()
                for doc in raw.split("\n\n") if doc.strip()]
        return docs[:args.max_docs] if args.max_docs > 0 else docs
    return list(token_partition.iter_texts(args.config, args.max_docs, args.max_chars))


def tokenize(tokenizer, texts: list[str], batch: int = 64) -> list[int]:
    """Fluxo de IDs com o token de fim de documento entre os documentos."""
    ids, eos = [], tokenizer.eos_token_id
    for start in range(0, len(texts), batch):
        for doc in tokenizer(texts[start:start + batch], add_special_tokens=False)["input_ids"]:
            ids.extend(doc)
            if eos is not None:
                ids.append(eos)
    return ids


def codes_within(counts: list[int], max_layers: int) -> tuple[list[str], list[int], int]:
    """Codigo de Huffman do vocabulario inteiro com a menor suavizacao aditiva
    (0, 1, 2, 4, ...) cuja profundidade caiba em `max_layers`.
    Devolve (codigos, contagens suavizadas, suavizacao)."""
    minimum = math.ceil(math.log2(len(counts)))
    if max_layers < minimum:
        raise ValueError(f"{len(counts)} tokens exigem ao menos {minimum} niveis, o limite e {max_layers}")
    smoothing = 0
    while True:
        smoothed = [count + smoothing for count in counts]
        codes = token_partition.huffman_codes(smoothed)
        if max(map(len, codes)) <= max_layers:
            return codes, smoothed, smoothing
        smoothing = 1 if smoothing == 0 else 2 * smoothing


def sample_batch(stream: torch.Tensor, batch: int, seq_len: int, generator, device):
    starts = torch.randint(0, stream.numel() - seq_len - 1, (batch,), generator=generator)
    window = stream[starts[:, None] + torch.arange(seq_len + 1)[None]]
    return window[:, :-1].to(device), window[:, 1:].to(device)


def eval_windows(stream: torch.Tensor, seq_len: int, batch: int, device, max_windows: int = 64, spread: bool = False):
    """Janelas consecutivas do inicio do fluxo; com `spread`, igualmente espacadas pelo fluxo todo."""
    available = (stream.numel() - 1) // seq_len
    count = min(available, max_windows)
    if count < 1:
        die("o conjunto de validacao e menor que uma janela; aumente --val-docs ou reduza --seq-len")
    chosen = [i * available // count for i in range(count)] if spread else range(count)
    rows = torch.stack([stream[i * seq_len:i * seq_len + seq_len + 1] for i in chosen])
    return [(rows[i:i + batch, :-1].to(device), rows[i:i + batch, 1:].to(device))
            for i in range(0, count, batch)]


@torch.no_grad()
def evaluate(model, windows, flat: bool) -> float:
    """NLL media por token (nats). `flat`: softmax padrao da base; senao, a arvore."""
    total, count = 0.0, 0
    for tokens, targets in windows:
        if flat:
            logits = model(tokens).logits.float()
            nll = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
        else:
            nll = model.token_nll(tokens, targets)
        total += nll.sum().item()
        count += nll.numel()
    return total / count


def main(argv=None):
    parser = argparse.ArgumentParser(prog="finetune_smol_tree.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL)
    parser.add_argument("-c", "--config", default="por_Latn", help="config do FineWeb2-HQ")
    parser.add_argument("--text-file", default=None, help="corpus local (documentos separados por linha em branco)")
    parser.add_argument("--out-dir", default="smol_tree_out")
    parser.add_argument("--max-docs", type=int, default=5000)
    parser.add_argument("--max-chars", type=int, default=4000)
    parser.add_argument("--val-docs", type=int, default=100)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--depth-limit", type=int, default=0, help="niveis maximos da arvore (padrao: camadas do modelo)")
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp32"), default="auto")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--emit", choices=("even", "end"), default="even",
                        help="even: bit j sai espacado pelas camadas (o desenho); end: todos os bits na ultima camada (so a cabeca)")
    parser.add_argument("--no-restrict", action="store_true", help="ablacao: atencao sem restricao pelo caminho")
    parser.add_argument("--freeze-head", action="store_true", help="treina so os LoRA e os vieses (menos memoria)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if args.steps < 0 or args.seq_len < 2 or args.batch < 1 or args.val_docs < 1:
        die("--steps, --seq-len, --batch e --val-docs invalidos", 2)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    dtype = torch.bfloat16 if (args.dtype == "bf16" or (args.dtype == "auto" and device == "cuda")) else torch.float32
    torch.manual_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    vocab, n_layers = base.config.vocab_size, base.config.num_hidden_layers

    texts = load_texts(args)
    if len(texts) <= args.val_docs:
        die(f"poucos documentos ({len(texts)}) para --val-docs {args.val_docs}", 1)
    train = torch.tensor(tokenize(tokenizer, texts[:-args.val_docs]), dtype=torch.long)
    val = torch.tensor(tokenize(tokenizer, texts[-args.val_docs:]), dtype=torch.long)
    if train.numel() <= args.seq_len + 1:
        die("o corpus de treino e menor que uma janela", 1)
    counts = torch.bincount(train, minlength=vocab).tolist()
    if len(counts) != vocab:
        die(f"o tokenizer produziu IDs fora do vocabulario do modelo ({vocab})", 1)

    codes, smoothed, smoothing = codes_within(counts, args.depth_limit or n_layers)
    spec = tree_lm.TreeSpec(codes)
    model = smol_tree.SmolTree(base, spec, rank=args.rank, alpha=args.alpha, restrict=not args.no_restrict, emit=args.emit).to(device)
    model.init_head(smoothed)
    if args.freeze_head:
        model.node_weight.requires_grad_(False)

    windows = eval_windows(val, args.seq_len, args.batch, device)
    baseline = evaluate(base, windows, flat=True)
    total = sum(counts)
    mean_len = sum(c * len(code) for c, code in zip(counts, codes)) / total
    trainable = model.trainable_parameters()
    print(json.dumps({"model": args.model, "layers": n_layers, "vocab": vocab, "tree_depth": spec.layers,
                      "smoothing": smoothing, "mean_code_len_bits": round(mean_len, 3),
                      "emit_layers": model.schedule.emit, "emit": args.emit, "restrict": not args.no_restrict,
                      "trainable_params": sum(p.numel() for p in trainable), "train_tokens": train.numel(),
                      "val_tokens": val.numel(), "baseline_nll": round(baseline, 4),
                      "baseline_ppl": round(math.exp(baseline), 3)}), flush=True)

    start = time.time()

    def report(step: int, loss=None):
        nll = evaluate(model, windows, flat=False)
        record = {"step": step, "val_nll": round(nll, 4), "val_ppl": round(math.exp(min(nll, 50)), 3),
                  "seconds": round(time.time() - start, 1)}
        if loss is not None:
            record["train_loss"] = round(loss, 4)
        print(json.dumps(record), flush=True)

    report(0)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    generator = torch.Generator().manual_seed(args.seed)
    loss = None
    for step in range(1, args.steps + 1):
        scale = min(1.0, step / max(args.warmup, 1)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / max(args.steps, 1))))
        for group in optimizer.param_groups:
            group["lr"] = args.lr * scale
        tokens, targets = sample_batch(train, args.batch, args.seq_len, generator, device)
        loss = model.loss(tokens, targets)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            report(step, loss.item())

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = {name for name, p in model.named_parameters() if p.requires_grad}
    torch.save({name: p.detach().cpu() for name, p in model.named_parameters() if name in names}, out_dir / "adapter.pt")
    (out_dir / "codes.json").write_text(json.dumps({"model": args.model, "smoothing": smoothing, "depth": spec.layers,
                                                    "codes": codes}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
