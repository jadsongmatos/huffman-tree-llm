"""sonda_escala - tempo e memoria de attention_matrix.layer_masks com o vocabulario do SmolLM3.

Contagens Zipf (test_token_partition.zipf_counts) para V = 128.256, arvore de Huffman e uma
janela de 64 tokens sorteados delas; mede as mascaras das variantes "tree" e "smol".

Uso:  python tools/sonda_escala.py
"""
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402,F401
import attention_matrix as am  # noqa: E402
import token_partition  # noqa: E402
from test_token_partition import zipf_counts  # noqa: E402

for V in (128_256,):
    t0 = time.time(); counts = zipf_counts(V); codes = token_partition.huffman_codes(counts)
    D = max(map(len, codes)); print(f"V={V} D={D} huffman {time.time()-t0:.1f}s", flush=True)
    import random
    rng = random.Random(0); seq = rng.choices(range(V), weights=counts, k=65)
    for variant in ("tree", "smol"):
        t0 = time.time(); masks = am.layer_masks(codes, seq[:-1], seq[1:], variant)
        c = am.combined_count(masks)
        print(f"  {variant}: masks {tuple(masks.shape)} em {time.time()-t0:.1f}s, "
              f"pico RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MB, soma={int(c.sum())}", flush=True)
