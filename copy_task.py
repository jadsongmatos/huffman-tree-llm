#!/usr/bin/env python3
"""
copy_task - probe de copia (inducao): TreeLM contra um Transformer denso.

Cada sequencia e [a_1 .. a_m | a_1 .. a_m] com tokens uniformes: a primeira
metade e imprevisivel (perda ln V) e a segunda so pode ser acertada copiando o
que ja apareceu. As metricas sao medidas so nas posicoes de copia.

Modelos (-k/--kind):
  tree              TreeLM sobre a arvore de Huffman do vocabulario (L = profundidade).
  dense             Transformer denso causal com o mesmo numero total de parametros.
  dense-same-width  Transformer denso com as mesmas L camadas e largura (menos parametros).

Uso:
  copy_task.py -k KIND [--vocab N] [--zipf] [--m N] [--d-model N] [--heads N]
               [--steps N] [--batch N] [--lr X] [--warmup N] [--eval-every N] [--seed N]

Com --zipf os tokens seguem Zipf(1) em vez de uniformes e a arvore de Huffman da
TreeLM usa as contagens esperadas (profundidade variavel, codigos longos).

Saida: uma linha JSON por avaliacao em stdout (a primeira descreve o modelo). A ultima
avaliacao inclui `gen_copy_acc`, a acuracia de copia em geracao gulosa autoregressiva.
"""
import argparse
import json
import math
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn

import tree_lm

KINDS = ("tree", "dense", "dense-same-width")


class DenseBlock(nn.Module):
    def __init__(self, d_model: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1 = tree_lm.RMSNorm(d_model)
        self.norm2 = tree_lm.RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.up = nn.Linear(d_model, 4 * d_model, bias=False)
        self.down = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, x):
        batch, length, d_model = x.shape
        qkv = self.qkv(self.norm1(x)).view(batch, length, 3, self.heads, d_model // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(attended.transpose(1, 2).reshape(batch, length, d_model))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class DenseLM(nn.Module):
    """Transformer denso causal (pre-norm, GELU) com softmax padrao sobre o vocabulario."""

    def __init__(self, vocab: int, d_model: int, layers: int, heads: int, max_len: int):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.blocks = nn.ModuleList(DenseBlock(d_model, heads) for _ in range(layers))
        self.norm = tree_lm.RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, tokens):
        x = self.embed(tokens) + self.pos(torch.arange(tokens.shape[1], device=tokens.device))
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def zipf_probs(vocab: int) -> torch.Tensor:
    weights = 1.0 / torch.arange(1, vocab + 1, dtype=torch.float64)
    return (weights / weights.sum()).float()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build(kind: str, args):
    """Devolve (modelo, camadas). `dense` ajusta a largura ao total de parametros da TreeLM."""
    counts = [max(1, round(1e9 * float(p))) for p in zipf_probs(args.vocab)] if args.zipf else [1] * args.vocab
    spec = tree_lm.TreeSpec.from_counts(counts)
    max_len = 2 * args.m

    def tree():
        torch.manual_seed(args.seed)
        return tree_lm.TreeLM(spec, d_model=args.d_model, n_heads=args.heads, max_len=max_len)

    def dense(width):
        torch.manual_seed(args.seed)
        return DenseLM(args.vocab, width, spec.layers, args.heads, max_len)

    if kind == "tree":
        return tree(), spec.layers
    if kind == "dense-same-width":
        return dense(args.d_model), spec.layers
    target = count_parameters(tree())
    widths = range(args.heads, 8 * args.d_model + 1, args.heads)
    best = min(widths, key=lambda width: abs(count_parameters(dense(width)) - target))
    return dense(best), spec.layers


def make_batch(batch: int, m: int, vocab: int, generator, probs=None):
    if probs is None:
        first = torch.randint(0, vocab, (batch, m), generator=generator)
    else:
        first = torch.multinomial(probs, batch * m, replacement=True, generator=generator).view(batch, m)
    sequence = torch.cat([first, first], dim=1)
    return sequence[:, :-1], sequence[:, 1:]


def copy_metrics(model, kind: str, tokens, targets, m: int) -> tuple[float, float]:
    """Perda (nats) e acuracia nas posicoes de copia, onde o alvo ja apareceu."""
    copy = slice(m - 1, None)
    with torch.no_grad():
        if kind == "tree":
            nll = model.token_nll(tokens, targets)
            z, active = model.forward_logits(tokens, targets)
            bits = model.bit_table[targets][..., 1:].permute(2, 0, 1)
            # a descida gulosa acerta o token quando todo bit ativo do caminho do alvo e acertado
            correct = (((z > 0).long() == bits) | ~active).all(0)
            return nll[:, copy].mean().item(), correct[:, copy].float().mean().item()
        logits = model(tokens)[:, copy]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets[:, copy].reshape(-1))
        return loss.item(), (logits.argmax(-1) == targets[:, copy]).float().mean().item()


def generation_copy_accuracy(model, kind: str, first_half, m: int) -> float:
    """Copia em geracao gulosa: o prompt e a primeira metade e o modelo gera as m seguintes."""
    with torch.no_grad():
        if kind == "tree":
            out = model.generate(first_half, n_new=m)
        else:
            out = first_half
            for _ in range(m):
                out = torch.cat([out, model(out)[:, -1].argmax(-1)[:, None]], dim=1)
    return (out[:, m:] == first_half).float().mean().item()


def train(kind: str, model, args, probs=None) -> None:
    generator = torch.Generator().manual_seed(args.seed)
    eval_tokens, eval_targets = make_batch(256, args.m, args.vocab, torch.Generator().manual_seed(999), probs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    start = time.time()
    for step in range(1, args.steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = args.lr * min(1.0, step / args.warmup)
        tokens, targets = make_batch(args.batch, args.m, args.vocab, generator, probs)
        if kind == "tree":
            loss = model.loss(tokens, targets)
        else:
            loss = F.cross_entropy(model(tokens).reshape(-1, args.vocab), targets.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            copy_loss, copy_acc = copy_metrics(model, kind, eval_tokens, eval_targets, args.m)
            record = {"step": step, "train_loss": round(loss.item(), 4),
                      "copy_loss": round(copy_loss, 4), "copy_acc": round(copy_acc, 4),
                      "seconds": round(time.time() - start, 1)}
            if step == args.steps:
                gen_acc = generation_copy_accuracy(model, kind, eval_tokens[:, :args.m], args.m)
                record["gen_copy_acc"] = round(gen_acc, 4)
            print(json.dumps(record), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="copy_task.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("-k", "--kind", choices=KINDS, required=True)
    parser.add_argument("--vocab", type=int, default=64)
    parser.add_argument("--zipf", action="store_true", help="tokens Zipf(1) em vez de uniformes")
    parser.add_argument("--m", type=int, default=16, help="tamanho da metade copiada")
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    probs = zipf_probs(args.vocab) if args.zipf else None
    chance = float(-(probs * probs.log()).sum()) if args.zipf else math.log(args.vocab)
    model, layers = build(args.kind, args)
    print(json.dumps({"kind": args.kind, "params": count_parameters(model), "layers": layers,
                      "vocab": args.vocab, "zipf": args.zipf, "m": args.m,
                      "chance_loss": round(chance, 4)}),
          flush=True)
    train(args.kind, model, args, probs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
