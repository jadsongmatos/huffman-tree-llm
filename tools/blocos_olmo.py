"""Quanto a mascara da arvore pula de blocos 128x128 (a granularidade do FlexAttention).

SIMULACAO: tokens iid com lei de Zipf (s=1), vocabulario do tokenizador do OLMo 3
(100.278 IDs usados + 74 de preenchimento nunca vistos), corpus de 5,93T tokens para
os pesos da arvore, sequencia de 8192 tokens (o comprimento do pretreino do 7B).
Nao e texto real: texto real tem mais agrupamento local.

Compara, por camada, as celulas lidas, os blocos com alguma celula visivel na ordem
original e os blocos quando consultas e chaves sao agrupadas por no (ordem estavel).
Mascara sem a chave 0 sempre visivel (a regra do SmolTree), so a da subarvore.

Uso:  python tools/blocos_olmo.py   (saida: tabela em stdout)
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from token_partition import huffman_codes  # a mesma funcao que gera a arvore do projeto

V_USED, V_PAD, N_CORPUS = 100_278, 74, 5.93e12
T, B = 8192, 128
NB = T // B

rank = np.arange(1, V_USED + 1, dtype=np.float64)
p = (1.0 / rank) / (1.0 / rank).sum()
counts = [int(round(N_CORPUS * pi)) for pi in p] + [0] * V_PAD
codes = huffman_codes(counts)
lens = np.array([len(c) for c in codes], dtype=np.int64)
code_int = np.array([int(c, 2) for c in codes], dtype=np.int64)
D = int(lens.max())
used_depth = int(lens[:V_USED].max())
mean_len = float((p * lens[:V_USED]).sum())
print(f"D={D}  (so com IDs usados: {used_depth})  comprimento medio do codigo={mean_len:.2f} bits")
print(f"P(dois tokens iguais) = {(p**2).sum():.4f} -> pares iguais esperados por bloco "
      f"{B*B*(p**2).sum():.0f}")

rng = np.random.default_rng(0)
seq = rng.choice(V_USED, size=T + 1, p=p)
inputs, targets = seq[:-1], seq[1:]

causal = np.tri(T, dtype=bool)  # [t, s] = s <= t
tri_blocks = np.tril(np.ones((NB, NB), dtype=bool))
causal_cells = T * (T + 1) / 2
causal_blocks = int(tri_blocks.sum())

rows = []
t0 = time.time()
for layer in range(1, D + 1):
    level = layer - 1
    m = np.minimum(level, lens)
    key = (np.int64(1) << m) | (code_int >> (lens - m))
    qk, kk = key[targets], key[inputs]
    mask = (qk[:, None] == kk[None, :]) & causal
    density = mask.sum() / causal_cells
    plain = mask.reshape(NB, B, NB, B).any(axis=(1, 3))
    plain_blocks = int((plain & tri_blocks).sum())
    order_q = np.argsort(qk, kind="stable")
    order_k = np.argsort(kk, kind="stable")
    ordered = mask[np.ix_(order_q, order_k)].reshape(NB, B, NB, B).any(axis=(1, 3))
    ordered_blocks = int(ordered.sum())
    rows.append((layer, len(np.unique(qk)), density,
                 plain_blocks / causal_blocks, ordered_blocks / causal_blocks))

print(f"({time.time() - t0:.0f}s)")
print("camada  nos(q)  celulas lidas  blocos mantidos  blocos mantidos")
print("                (do causal)    (ordem original) (agrupado por no)")
for layer, nodes, dens, plain, ordered in rows:
    if layer in (1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, D) or layer == D:
        print(f"{layer:>6}  {nodes:>6}  {dens*100:>11.2f}%  {plain*100:>14.1f}%  {ordered*100:>14.1f}%")
arr = np.array([r[2:] for r in rows])
print(f"media das {D} camadas: celulas lidas {arr[:,0].mean()*100:.1f}% | "
      f"blocos (original) {arr[:,1].mean()*100:.1f}% | blocos (agrupado) {arr[:,2].mean()*100:.1f}%")
