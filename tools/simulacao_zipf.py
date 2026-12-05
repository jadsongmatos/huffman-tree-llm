#!/usr/bin/env python3
"""
simulacao_zipf - fracao de blocos que a atencao da arvore calcula, numa simulacao Zipf.

SIMULACAO, nao texto real: contagens de Zipf (s = 1) para V = 100.278 IDs (o vocabulario
do tokenizador do OLMo 3) e N ~ 5,93T tokens (contagem do ID de posto r: N / (r * 12,1),
12,1 ~ H(V) = soma de 1/r), arvore de Huffman pelo build_tree.build, uma sequencia de
4096 tokens sorteados i.i.d. dessas contagens (semente 0) e blocos 128 x 128. Para cada
camada: os blocos que tree_attention calcula (consultas e chaves reordenadas por no) e
os blocos com alguma celula visivel na ordem original, contra os 528 blocos de uma
atencao causal densa. Texto real repete tokens em rajadas, entao os numeros mudam.

Uso:  python tools/simulacao_zipf.py [--seq-len 4096] [--seed 0] [--block 128]
Saida: JSON em stdout. E a simulacao citada no README (23,8% em media; 71 de 528 blocos
na ultima camada; 528 de 528 na ordem original).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

import build_tree  # noqa: E402
import tree_attention as ta  # noqa: E402
import tree_lm  # noqa: E402

VOCAB, CORPUS, HARMONIC = 100_278, 5.93e12, 12.1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="simulacao_zipf.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--block", type=int, default=128)
    args = parser.parse_args(argv)

    counts = [int(CORPUS / (rank + 1) / HARMONIC) for rank in range(VOCAB)]
    tree = build_tree.build(counts)
    spec = tree_lm.TreeSpec(tree["codes"])
    generator = torch.Generator().manual_seed(args.seed)
    sequence = ta._sample_tokens(tree["counts"], 1, args.seq_len, generator)
    tokens, targets = sequence[:, :-1], sequence[:, 1:]
    block = args.block
    rows = -(-args.seq_len // block)
    layers, computed, causal = [], 0, 0
    for layer in range(1, spec.layers + 1):
        layout = ta.TreeLayout(spec.anc[targets, layer], spec.anc[tokens, layer], (block, block))
        stats = layout.stats()
        original = layout.original_mask()[0]
        padded = rows * block
        grid = torch.zeros(padded, padded, dtype=torch.bool)
        grid[: args.seq_len, : args.seq_len] = original
        original_blocks = int(grid.view(rows, block, rows, block).any(3).any(1).sum())
        computed, causal = computed + stats["blocks"], causal + stats["causal_blocks"]
        layers.append({"layer": layer, "blocks": stats["blocks"], "causal_blocks": stats["causal_blocks"],
                       "block_fraction": round(stats["block_fraction"], 4), "blocks_in_original_order": original_blocks,
                       "cell_fraction": round(stats["cell_fraction"], 4)})
    report = {"simulation": "Zipf s=1, tokens i.i.d.", "vocab": VOCAB, "depth": spec.layers,
              "mean_code_len_bits": round(tree["mean_code_len_bits"], 3), "seq_len": args.seq_len, "seed": args.seed,
              "block": block, "block_fraction": round(computed / causal, 4), "layers": layers}
    json.dump(report, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
