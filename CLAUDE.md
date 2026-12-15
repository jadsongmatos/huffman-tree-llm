# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A research prototype: an LLM whose vocabulary is a **Huffman tree built only from token frequencies
in the dataset** (no training involved). Tree depth D = number of layers; layer k+1 corresponds to
tree level k. Each layer emits one bit of the next token's Huffman code. This is a hierarchical
softmax spread across the layers, and there is **no LM head**. Attention in a layer only reads the
keys in the subtree of the path decided so far, so it gets more selective with depth. Each layer
has **two weight modules**, and the path picks one of them per token.

This is its own git repo (nested inside `DLGDN2/`, but unrelated to the parent's
`looped_qwen_gdn2` project and its CLAUDE.md). The README, docstrings, comments and commit messages
are in Brazilian Portuguese. Code comments are mostly unaccented and the README is accented. Match
that. Test names and test docstrings are in English.

Only the dense-attention path has run on a GPU, all of it on the H100 (below):
- 8-step runs of the real config, all-AdamW on 2026-12-05 and Muon on 2026-12-06;
- an 8-step run of the `--emit end` control;
- a 20-epoch memorization run on the Bible, 2026-12-06.

The flex and fa4 backends, their speedups, and the FA4 kernel's numerical correctness are all
unmeasured.

## Commands

```bash
pip install -r requirements.txt
pytest -q                                   # 486 pass, ~90s on an idle CPU; 3 grouped_mm tests skip without CUDA, the CuTe one without cutlass
pytest -q test_tree_attention.py            # one module
pytest -q test_tree_lm.py -k incremental    # one test by name
```

On the H100 box, use the project venv, hide the GPUs so the suite stays off the shared cards, and cap
the threads: `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 .venv/bin/python -m pytest -q`. With the box
loaded by other jobs, the capped run took 132 s. Uncapped, one run took 301 s and another passed 20 min
without finishing.

The tests are fully offline. They build tiny `SmolLM3Config`s and local tokenizers in `tmp_path`,
and they never download anything. About 42s of the run is the Zipf simulation in `test_tools.py`.
Without `transformers`, several test modules skip via `importorskip`.

Pipeline with real data (these need HF access):

```bash
python build_tree.py -t HuggingFaceTB/SmolLM3-3B-Base -c por_Latn -o tree.json
python train_smol_tree_full.py --tree tree.json --attention dense|flex|fa4 [--dtype bf16]
python tree_attention.py --tree tree.json --seq-len 4096 [--bench]   # block fraction per layer; --bench needs CUDA
python attention_matrix.py -o figuras/matriz_atencao_completa.png      # regenerates the README figure
```

`count_shards.py` builds the same tree from pre-tokenized raw shards (OLMo-core format, local or
HTTP). It can resume with `--state` and loads neither torch nor the tokenizer to count.

`tokenizar_shards.py` produces such shards from a Hub parquet dataset. The default is FineWeb2-HQ
`por_Latn`.
- Each parquet becomes `<name>.u32` (raw uint32 IDs) and `<name>.docs.npy` (document starts).
- The ID stream is the training stream (`ft.tokenize`): every document ends with EOS. On real data,
  1,000 documents at the start of a shard and 138 at its end matched `ft.tokenize` exactly.
- It reads only the `text` column. In FineWeb2-HQ, `embeddings` is about 3/4 of each parquet's bytes.
- It resumes where it stopped.
- **Measured on all of FineWeb2-HQ `por_Latn` (2026-12-11):**
  - 224 parquets gave 18,135,468 documents and 15,170,012,253 tokens.
  - With `-j 32` on the loaded box it took 43 min. Each parquet took a median 234 s, ~295k tokens/s
    per process. One process alone did ~425k.
  - The shards take 57 GiB, or 35 GiB on disk, since the volume compresses them.
  - Documents average 836 tokens, with a median of 370, a p99 of 7,052 and a max of 201,022. Most
    tokens sit in long documents. Only 33% of tokens are in documents that fit whole in a
    1,024-token window, 55% for 2,048 and 72.5% for 4,096.

```bash
python tokenizar_shards.py -o $B/huffman_runs/fineweb2hq_por_smollm3 -j 32
ls $B/huffman_runs/fineweb2hq_por_smollm3/*.u32 | grep -v 000_00223 > lista     # the last parquet is held out
python count_shards.py -V 128256 -d uint32 -j 32 --list lista --state contagem.npz -o tree.json
```

**D grows with the corpus, as about log2 of the tokens counted:**

| corpus | tokens | D |
| --- | --- | --- |
| the Bible | 1.47M | 21 |
| 5,000 FineWeb2-HQ docs | 2.78M | 22 |
| the Bible ×20 | 59.2M | 26 |
| two FineWeb2-HQ parquets | 171M | 27 |
| **223 of the 224 FineWeb2-HQ `por_Latn` parquets** | **15.11B** | **34** |

- Each extra level is one more layer of 2 modules, ~156M params.
- On the full corpus, the mean code is 10.728 bits (entropy 10.703).
- 7,209 IDs never occur. Here, and on the two parquets (47,919), they add no depth, because tokens
  seen only once are already as light as they are.
- **The full-corpus tree is `$B/huffman_runs/tree_fineweb2hq_por_smollm3.json`** (2026-12-14).
  `000_00223` (56.2M tokens) is held out of the count for validation.
- At D = 34, `SmolTreeFull` has 5.234B params on Muon, (2D − 1) modules × 78.12M, and ~5.76B in
  all. Per token it runs one module per layer, 2.66B, against the 2.81B of SmolLM3's 36 layers.

**Training on the shards (`--shards`, `dados_shards.py`).** The text path would tokenize the corpus
at every start (~10 h for 15B tokens) and keep it in RAM as int64 (121 GB). `--shards` takes the
same list that `count_shards.py` counted for the tree, and memmaps the `.u32` files.

```bash
python train_smol_tree_full.py --shards lista --val-shard $B/huffman_runs/fineweb2hq_por_smollm3/000_00223.u32 \
    --tree $B/huffman_runs/tree_fineweb2hq_por_smollm3.json --dtype bf16 --grad-checkpoint \
    --seq-len 1024 --batch 8 --accum 32 --schedule wsd --save-every 100 --snapshot-every 4000 --out-dir $B/huffman_runs/<run>
```

- **Windows are drawn without replacement.** A shard of n tokens has `(n - 1) // L` windows of
  `L + 1` tokens, window k starting at `k·L`, so neighbouring windows' targets touch without repeating
  or skipping a token.
  - An epoch is a permutation of every window of every shard, seeded by `(--seed, epoch)`.
  - `sample_batch` (the text path) draws with replacement. Over one epoch's worth of windows, that
    would leave ~37% (1/e) of the corpus unseen and repeat other parts.
- **The data state is one number,** the windows already used. The checkpoint stores it as
  `"windows"`, and a resume continues from it.
  - A batch depends only on its position in the stream, so the resume is exact even with another
    `--batch` or `--accum`.
  - Checked by hand: without the restore, the shards resume test fails (val NLL 3.8421 against
    3.8417).
  - **Resume with the same `--seq-len` and `--seed`.** The position counts windows of that length,
    in that seed's order. With either changed, the run silently goes on with other data.
- On the real 223 shards (CPU, 2026-12-14): 14,759,476 windows of 1,024 per epoch. The first
  permutation takes 0.5 s and 0.57 GiB. A batch of 8×1024 reads in 2.6 ms, against ~1.5 s for its
  forward+backward on the GPU.
- `--val-shard` gives the eval windows: 64, spread over the shard, the same as `ft.eval_windows(...,
  spread=True)`.
- `--shards` requires `--tree` and `--val-shard`, and excludes `--text-file`.
- **`--schedule wsd`** holds the LR after warmup and decays it linearly to `--min-lr-ratio` over the
  last `--decay-frac` steps (default 0.2). `--steps` only decides where the decay starts, so a
  checkpoint from the constant part can continue with a larger `--steps`. `cosine` stays the default
  and is computed exactly as before (`lr_scale`).
- **Records now carry `tokens` and `tok_s`.** `tok_s` covers the training tokens since the previous
  eval, eval time excluded and checkpoint writes included.
- **`--snapshot-every N`** keeps the weights alone in `pesos_passoNNNNNNN.pt` every N steps (11.5 GB
  at D = 34), next to the rolling `checkpoint.pt` (~24 GB with the optimizer state). All writes,
  `model.pt` included, go through a `.tmp` and a rename.

Verification tooling in `tools/` (run from the repo root; outputs are checked into
`tools/resultados/` and `tools/mutacao/resultados/`):

```bash
python tools/mutacao/executar.py tree_attention            # mutation test one list
python tools/mutacao/executar.py attention_matrix --checar # only check that mutants still apply
python tools/simulacao_zipf.py > tools/resultados/simulacao_zipf.json
```

**Keeping the mutation lists in sync:** `test_tools.py` asserts that every mutant snippet in
`tools/mutacao/mutantes_*.py` still occurs **exactly once** in the code. Editing `count_shards.py`,
`attention_matrix.py`, `tree_attention.py`, `smol_tree.py` or `train_smol_tree_full.py` can
therefore break `test_tools.py`. If it does, update the mutant's snippet; do not delete the
mutant. `test_tools.py` also asserts that the Zipf simulation reproduces the numbers quoted in the
README, so a change to block layout logic must update both the README and the saved JSON.

## Running on the shared H100 box (this machine)

Verified 2026-12-06. The project has its own venv, `.venv` (gitignored), with the **newest release
of every dependency**, which is the user's standing preference: torch 2.15.0+cu132, transformers
5.26.0, datasets 5.2.0, triton 3.9.0, and the optional `fa4` deps (`kernels` 0.19.1,
`nvidia-cutlass-dsl` 4.9.0, `apache-tvm-ffi` 0.1.16). It does not touch the parent project's
conda env. It also needs none of that env's workarounds: there is no torchvision/torchaudio to
hide (the old `huffman_runs/shim`), and no `LD_LIBRARY_PATH` for pyarrow's GLIBCXX.

```bash
B=/home/jovyan/compartilhado/DLGDN2
export HF_HOME=$B/hf_cache                # SmolLM3-3B-Base is cached here; / is an ephemeral overlay
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=<n>           # before python starts; all GPUs are shared with others
.venv/bin/python train_smol_tree_full.py --tree $B/huffman_runs/tree_por_Latn_5000.json \
    --dtype bf16 --grad-checkpoint --out-dir $B/huffman_runs/<run>
```

### The venv's interpreter lives on the volume

`/` is an ephemeral overlay. The first `.venv` pointed at a uv-managed Python under
`/root/.local/share/uv`, which disappeared with the container and left the venv dead: a dangling
`python` and an empty site-packages. The parent env's `python3.12` cannot seed a venv either,
because it is itself derived from that same vanished install. uv and CPython 3.12.16 now live under
`$B/huffman_runs/` (`uv/`, `python/`). To rebuild:

```bash
$B/env/bin/python3.12 -m pip install --target $B/huffman_runs/uv uv     # only if huffman_runs/uv is gone
export UV_PYTHON_INSTALL_DIR=$B/huffman_runs/python UV_CACHE_DIR=$B/huffman_runs/uv_cache
UV=$B/huffman_runs/uv/bin/uv
$UV python install 3.12 && $UV venv --python 3.12 --managed-python .venv
$UV pip install --python .venv/bin/python -U -r requirements.txt kernels nvidia-cutlass-dsl "apache-tvm-ffi>=0.1.11"
```

torch 2.15.0 ships only `cu132` and `cu134` builds, and the driver here is 580.178 (CUDA 13.0).
The `cu132` build, the PyPI default, runs on it through CUDA minor-version compatibility: a bf16
matmul, a `torch.compile`d triton kernel and the training run below all worked on the H100.

### The tree

`huffman_runs/tree_por_Latn_5000.json` was built with the `build_tree` defaults (5,000 por_Latn
docs, 2.78M tokens):
- D = 22, and 98,773 of the 128,256 IDs never occur.
- `SmolTreeFull` has 3.885B params with `--emit even` and 2.244B with `--emit end`.
- Baseline SmolLM3 val NLL is 2.0407.

### Memory and speed, measured (bf16, default 4×256 batch, dense attention)

**With Muon (2026-12-06, `.venv`, torch 2.15), the real D = 22 config with `--grad-checkpoint`,
8 steps:**
- Peak is **23.74 GiB** (24.33 reserved), against 36.32 GiB with the old all-AdamW optimizer below.
- That 12.6 GiB drop is what the state sizes predict, about 13.4 GB:
  - Muon keeps one bf16 buffer for its 3.359B params, where AdamW kept two.
  - AdamW still keeps two buffers, but only for the other 0.526B params.
  - AdamW's foreach temporary now covers only those 0.526B.
- Muon's step took **0.84–0.98 s**: Newton–Schulz runs on 2 modules × 7 projections × 22 layers.
  AdamW's step took 0.02 s.
- Other jobs held GPU 3 at 100% during this run, so the total time per step was not measured
  cleanly.
- fp32 would need ~12 B/param on the Muon side and 16 on the AdamW side: ~45 GiB before
  activations. That is an estimate, not a run.

**Before Muon (2026-12-05, all-AdamW, parent conda env), same config:**
- Peak through backward is 29.09 GiB, which is 8 B/param plus 0.14 GiB.
- Peak during `optimizer.step()` is **36.32 GiB**. The default AdamW is foreach, and its step
  allocates a temporary the size of all params, another 2 B/param.
- Fused AdamW would remove that temporary and bring the peak down to ~29.1 GiB. That is inferred:
  on the control, the fused step peak equalled the backward peak.

**The `--emit end` control (2.244B params):**
- With checkpointing and fused AdamW it peaked at 16.86 GiB. Fused AdamW was enabled through a
  wrapper, because the repo uses the default AdamW.
- Without checkpointing, forward/backward added ~9.4 GiB.

With all-AdamW, fp32 was out at 16 B/param.

**Step-0 NLL is worse than uniform.** Before any optimizer step, the D = 22 model built by
`from_base` + `init_head` scores val NLL **14.24**. That is above the uniform 11.76 (ln 128256),
and the base model scores 2.14 on the same 50 docs. 8 Muon steps bring it to 13.32. Step 0 does
not depend on the optimizer. Not investigated: dropping 14 of 36 layers through `layer_map` and
restricting attention both change `h` before the head ever sees it.

**Speed — measure on a quiet GPU, or the number is the other jobs' load.** The first runs took
4.8–6.4 s/step and 17.6 s per eval pass (16 batches) on a GPU other jobs held at 100%. On a nearly
idle H100 (GPU 1 at ~5%, 2026-12-06), the same D = 22 Muon config, steps 2–11 of 12 (the A/B swapped
`ModuleLinear.forward` in one process):

| `ModuleLinear` path | s/step, mean (median) | eval pass | peak |
| --- | --- | --- | --- |
| boolean masks (reference, CPU/fp32 path) | 1.04 (1.34) | 2.6 s | 23.74 GiB |
| `F.grouped_mm` (CUDA bf16 default) | **0.67 (0.72)** | 1.2 s | 23.74 GiB |

So most of the old 4.8–6.4 s was the shared GPU, and the syncs cost about a third of a quiet step.
The mask path syncs 7 times in forward and 5 in backward per 2-module call, counted with
`torch.cuda.set_sync_debug_mode`: ~2,800 per step at D = 22 with `--grad-checkpoint` (the recompute
repeats the forward). The parent project documents the same failure under "GPU→CPU syncs are the
expensive mistake here". The NLL agrees to bf16 noise (13.2454 vs 13.2451 at step 0).

### D = 34, the full-corpus tree: memory and speed (2026-12-14)

Probe script: `$B/huffman_runs/sonda_d34/sonda_d34.py`, kept outside the repo. Its output is
`sonda.jsonl` next to it.
- It builds the model the way training does: `from_base` + `init_head`, Muon + AdamW,
  `--grad-checkpoint`, dense attention, bf16.
- It times forward+backward of one micro-batch apart from the optimizer step, on real tokens of the
  held-out `000_00223`.
- It ran on GPU 3, which another job held at ~50%, so these are shared-GPU numbers. Steps 4–11 of
  11, medians:

| micro-batch | fwd+bwd | optimizers | s/step | tokens/s | peak |
| --- | --- | --- | --- | --- | --- |
| 4×1024 | 0.74 s | 0.57 s | 1.32 | 3,113 | 34.25 GiB |
| 8×1024 | 1.50 s | 0.64 s | 2.14 | 3,823 | 35.27 GiB |
| 16×1024 | 2.80 s | 0.64 s | 3.44 | 4,757 | 47.13 GiB |
| 4×4096 | 4.35 s | 0.59 s | 4.93 | 3,322 | 60.77 GiB |
| 32×1024, 8×4096 | out of memory at ~68 GiB, all the GPU had free | | | | |

- **Forward+backward is linear in tokens, ~5.5k tokens/s at every batch.** A bigger batch does not
  speed it up. Only the optimizer step, ~0.6 s and fixed per step, gets diluted by more tokens per
  step, e.g. with `--accum`. At 8×1024 with `--accum 32`, the step is 262,144 tokens in ~48.7 s:
  ~5.4k tokens/s.
- **Dense attention makes 4096-token windows cost 55% more per token than 1024** (4.35 s against
  2.80 s for the same 16,384 tokens), and 13.6 GiB more.
- About 33 GiB of the peak is the state: bf16 weights and grads (4 B/param), Muon's buffer (2 B per
  Muon param) and AdamW's two buffers.
- **Step 0:** the D = 34 model scores NLL **12.59** on 64 spread 1024-token windows of `000_00223`.
  That is still above the uniform 11.76. SmolLM3-3B-Base scores **2.0118** on the same windows.

### Pilots of the full training (started 2026-12-14 23:59 UTC)

The question: which LR, and how fast the D = 34 model recovers from its step-0 NLL. The two runs
are `$B/huffman_runs/piloto_d34_lr1e-3` (GPU 3) and `piloto_d34_lr3e-4` (GPU 4).
- **Recipe:**
  - the D = 34 full-corpus tree, from the SmolLM3 weights;
  - `--shards arvore.lista --val-shard 000_00223.u32`;
  - 8×1024 tokens with `--accum 8`, so 65,536 tokens per step; 763 steps ≈ 50M tokens;
  - warmup 50, then a constant LR (`--schedule wsd --decay-frac 0`), so the runs differ only in LR;
  - an eval every 50 steps and a checkpoint every 100.

  The same `--seed` gives both the same windows.
- **Each run dir freezes its code in `codigo/`.** `VERSAO.txt` gives the commit and the uncommitted
  changes, and `retomar.sh` runs that copy. Editing the repo or switching branches therefore cannot
  change a run between a restart and its resume. Do the same for the full run.
- Over the 64 windows spread across all of `000_00223`, SmolLM3-3B-Base scores **1.97**. The D = 34
  model starts at **12.6544**.
- Resume after a container restart: `cd <run> && GPU=<n> setsid nohup ./retomar.sh >> treino.log
  2>&1 < /dev/null &`.

### Memorizing the Bible (`--val-docs 0`)

Can the D-layer tree model store a corpus verbatim? `--val-docs 0` trains on every document and
evaluates on the training text itself, in windows spread over the whole corpus (`eval_windows(...,
spread=True)`), so `val_nll` becomes training NLL.

- **Corpus:** `tools/preparar_biblia.py -o $B/huffman_runs/biblia/biblia.txt` downloads the public
  domain Bíblia Portuguesa Mundial from eBible.org. It keeps the 66 protestant-canon books, one
  chapter per document and one verse per line as `Livro C:V texto`. That is 1,189 documents and
  31,103 verses, 1,466,056 tokens, of which only 6,872 IDs are distinct.
- **Train with `--max-chars 0 --max-docs 0`.** The default `--max-chars 4000` cuts every long
  chapter and silently drops 15% of the text (1.24M of the 1.47M tokens survive). The model would
  then be scored on text it never saw. `memorizacao.py` checks the saved tree's counts against the
  corpus and reports `corpus_do_treino`.
- **Tree:** built from the Bible's own counts (no `--tree`). D = 21, at 9.49 bits per token, against
  10.47 with the FineWeb tree. The model has 3.728B params, 3.203B of them on Muon.
- **Baseline: SmolLM3-3B-Base already scores NLL 0.7387 (ppl 2.09) on this text**, probably because
  the Bible is in its pre-training data. That is the bar, not the uniform 11.76.
- **Run** `$B/huffman_runs/biblia_d21_s1024/`:
  - `retomar.sh` is idempotent: it resumes from `checkpoint.pt`. After a container restart, run
    `GPU=<n> setsid nohup ./retomar.sh >> treino.log 2>&1 < /dev/null &`.
  - Recipe: 4×1024 tokens per step, 20 epochs = 7,160 steps, the default lr 1e-3, an eval every
    179 steps and a checkpoint every 716.
  - Speed: **1.05 s/step** on a GPU shared with other jobs, so one epoch takes ~6 min, at a
    22.87 GiB peak. On an H100 that was idle at launch, the resumed part ran 2,864 steps in 33 min:
    **~0.7 s/step**, evals and checkpoints included.
  - NLL went 13.61 → 9.20 → 6.22 at steps 0/10/20.
  - **Finished on 2026-12-06 at val NLL 0.0498 (ppl 1.051) after 20 epochs**, ~15× below the base's
    0.7387. It passed the base at epoch 6, and the curve flattens at the end:

    | epoch | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | val NLL | 1.760 | 1.063 | 0.712 | 0.433 | 0.257 | 0.133 | 0.082 | 0.063 | 0.052 | 0.050 |

  - A container restart killed it at step 4,296. `retomar.sh` resumed it from that checkpoint, and
    the NLL kept falling across the seam: 0.1333 at step 4,296, then 0.1103 at 4,475.
  - The run dir keeps `model.pt` (7.5 GB), `treino.log`, and `checkpoint.pt` at step 7,160 (16 GB,
    with the optimizer state, to train further).
  - **Verbatim recall depends on how much context precedes the verse.** Measured with
    `tools/memorizacao.py` on `model.pt`, in 541 s on a shared H100. The output is the run dir's
    `memorizacao.jsonl`.

    | context before the verse | verses reproduced exactly |
    | --- | --- |
    | the true text, ≥ 512 tokens (teacher-forced, all 31,103 verses) | **99.41%** |
    | only the previous verse and the reference (greedy, 50 sampled) | 78% (similarity 0.88) |
    | only the reference, after an EOS (greedy, 50 sampled) | 2% (similarity 0.27) |

    So the model stores the text as a continuation of long context, not as something it can look up
    by reference. Given only "Atos 21:7", it writes a fluent verse, but the wrong one.
    - With full context, the per-token NLL is **0.0051** (0.007 bits/token).
    - 99.98% of tokens have p > 0.5, and 88.6% have p > 0.99.
    - 39 of the 66 books are at 100% exact verses. The worst is 2 Tessalonicenses, at 95.7%.
  - **`val_nll` overstates what is left to learn: 0.0498 against 0.0051.** The likely reason, not
    verified: `val_nll` scores every position of its 64 windows, including the first tokens of each
    window, which start mid-text with no context. `memorizacao.py` gives every token at least half
    a window. At step 20, before any memorization, the two agreed (6.220 vs 6.198).
- **Index run** `$B/huffman_runs/biblia_indice20_d21_s1024/`, started 2026-12-11. The question: can the
  model look a verse up by its reference when training also shows the verses out of order?
  - **Corpus:** `tools/preparar_biblia.py -o $B/huffman_runs/biblia/biblia_indice20.txt --indice 20`.
    - Each of the 20 copies is the 1,189 chapters in order, then every verse as its own document,
      shuffled.
    - Each copy has its own order. With one fixed order, the model could memorize the index as a
      sequence and predict each verse from the one before it, not from its reference.
    - 59,212,880 tokens. Per copy, 1,466,056 are the chapters and 1,494,588 the index.
  - **Pass `--tree` with the plain run's `tree.json`.**
    - Built from this corpus instead, the tree gets D = 26. The tokens that occur weigh 20× more
      against the ~121k IDs that never occur, which enter at weight 1.
    - The model would then have 26 layers instead of 21, so the comparison would no longer isolate
      the index. On a shared GPU it ran at 1.48 s/step.
    - With `--tree`, the model is the same as in `biblia_d21_s1024`, and only the data differs.
  - **Recipe:** the same as `biblia_d21_s1024`, with 14,457 steps. That is 20 passes over the chapters,
    as before, and 20 over the index. An eval runs every 400 steps and a checkpoint every 800.
  - **Evaluate** with `memorizacao.py --text-file biblia.txt` and compare with the table above. The
    "only the reference" row is the one the index targets. `corpus_do_treino` reads true, because
    the tree's counts are those of the plain Bible.
  - **Finished on 2026-12-11 at val NLL 0.1433 after the 14,457 steps.** That is above the plain
    run's 0.0498, but the two are not comparable: here the val windows also cover the shuffled index,
    where the next verse cannot be predicted.
  - **The index works: from the reference alone, 92% of verses come out exact, against 2%.**
    `memorizacao.py` with its default seed samples the same 50 verses for both runs:

    | context before the verse | plain run | with the index |
    | --- | --- | --- |
    | only the reference, after an EOS (greedy, 50 sampled) | 2% (similarity 0.27) | **92%** (0.96) |
    | only the previous verse and the reference (greedy, 50 sampled) | 78% (0.88) | **100%** (1.00) |
    | the true text, ≥ 512 tokens (teacher-forced, all 31,103 verses) | **99.41%** | 98.0% |
    | per-token NLL on that full-context pass | 0.0051 | **0.0036** |
    | tokens at p > 0.99 / p > 0.5 | 88.6% / 99.98% | 94.8% / 99.96% |

  - **Long-context recall got slightly worse while the per-token NLL improved.** More tokens are
    near-certain, but a few more fall below p = 0.5, and one such token spoils the verse. Books at
    100% exact verses went from 39 to 11, and the worst is now 1 Coríntios, at 92.9%. Not
    investigated.
  - `memorizacao.jsonl` keeps only the first 3 generation examples of each prompt, so the 4 failed
    reference-only verses cannot be read back from it.
  - **Four verses have no text in this translation:** Lucas 17:36, Atos 8:37, 15:34 and 24:7. Their
    chapter line ends in a space, which `load_texts` strips from the index document, so compare
    index documents with chapter lines through `rstrip()`.
- **`tools/memorizacao.py --out-dir <run> --text-file biblia.txt`** reads `model.pt`, or
  `checkpoint.pt` mid-run. It reports:
  - the per-token NLL of the whole corpus, in 1024 windows at a stride of 512;
  - the fraction of tokens and of whole verses with every token at p > 0.5, which greedy decoding
    reproduces exactly;
  - greedy generation of sampled verses from two prompts: the previous verse plus the reference, or
    the reference alone after an EOS.

  It took 140 s on the H100. The NLL it measures agreed with the run's `val_nll` at step 20
  (6.198 vs 6.220).

### Other traps

- After HF streaming, exit can die in finalization with `Fatal Python error: PyGILState_Release`.
  It comes from a `datasets` background thread, and by then every output has been written.
- `fa4`'s optional deps are installed in `.venv`, but `fa4` itself has still never run on a GPU.

## Architecture

Dependency chain: `adaptive_huffman` → `adaptive_dataset` → `token_partition` (Huffman codes)
→ `tree_lm` (`TreeSpec`, reference model) → `tree_attention` → `smol_tree` → `finetune_smol_tree` /
`build_tree` → `train_smol_tree_full`. `build_tree` and `train_smol_tree_full` reuse helpers from
`finetune_smol_tree` (`ft.load_texts`, `ft.tokenize`, `ft.die`). For a big corpus, the data path is
`tokenizar_shards` → `count_shards` (the tree) → `dados_shards` (the windows) →
`train_smol_tree_full --shards`, which reads its list with `count_shards.read_list`.

- **`TreeSpec`** (`tree_lm.py`) is the shared vocabulary-tree representation. It turns a list of
  codes (one per token ID) into tensors:
  - Node IDs are ordered by (depth, prefix), with the root at 0.
  - `anc[y, l]` is token y's node at depth `min(l-1, len(code))`.
  - `bit_table[y, l]` is bit l of y's code, or -1 when the code is shorter.
  - `lastbit` gives the module selector.
  - `child`, `node_token` and `router_row` are indexed by node; `router_row` is -1 on leaves.

  Every model registers these as non-persistent buffers.
- **`tree_lm.ModuleLinear`** on CUDA in bf16 sorts the tokens by module and runs one
  `F.grouped_mm`, with the group ends counted on the GPU, so no size crosses to the host. The
  boolean-mask loop is the reference and the CPU/fp32 path. A CUDA-only test compares outputs and
  grads with an fp32 reference, including a module that receives no tokens (its grad must be 0).
- **`tree_lm.TreeLM`** is the unoptimized reference that pins down the semantics: a learned sink,
  dense masks, and an incremental `step`/KV cache path. Tests check that the parallel path and the
  incremental path agree.
- **`smol_tree.TreeRunner`** is the common core for the SmolLM3 variants. It owns the schedule, the
  hierarchical head, the masks, the parallel forward (`_run`), the loss and generation. Subclasses
  supply `_embed`, `_rotary`, `_layer` and `_unembedding`:
  - `SmolTree` is a frozen pretrained base plus per-path `PathLoRA` on all 7 projections.
  - `SmolTreeFull` is fully trainable, with two real `ModuleLinear` weight sets per layer and no LoRA.
    `from_base` copies pretrained weights (both modules start identical) and uses `layer_map` to
    derive a D-layer model from the base's layer count.
- **`tree_attention.TreeLayout`** reorders queries by (path node, position) and keys by (token node,
  position), with key 0 at the front. In that order, the keys visible to a query are a contiguous
  `[lo, hi]` range plus key 0. It produces an exact `BlockMask` (partial vs full blocks).
  - Backends: `flex` (PyTorch FlexAttention), `fa4` (FlashAttention-4 from the HF Kernel Hub, with a
    CuTe `mask_mod` that reads `lo`/`hi` as `aux_tensors`), and `emulate` (dense PyTorch over only
    the cells a block kernel would touch, used to test block metadata on CPU).
  - Selected via `model.set_attention(...)`. `smol_tree.attend` dispatches on whether it received a
    dense mask or a `TreeLayout`.

### Invariants the tests enforce

- **Training is teacher-forced:** the path comes from the *target*, and every layer runs in parallel.
  At inference the path comes from the decided bits. `TreeRunner.generate` reprocesses the whole
  sequence with `free_last=True`, so only the last position descends freely.
- **Loss is the exact token NLL:** a sum of BCE (`softplus(z) - bit*z`) over the active bits of the
  code. That is why `val_ppl` is directly comparable to the base model's `baseline_ppl`.
- **Mask:** query t reads key s iff `s <= t` and the query's path node equals the key token's node at
  that depth. In the SmolLM3 variants, **position 0 is always visible** (SmolLM3 uses its first token
  as an attention sink, so no row is empty). `TreeLM` uses a learned sink instead.
- **Modules:**
  - Queries, `o`, and the FFN use the last bit of the *target path*.
  - Keys and values use the last bit of the *input token's own code*, so Q and K of the same module
    always meet.
  - Layers before the first emitted bit have one module.
- **Emission schedule (`emit_schedule`):**
  - `"even"` spaces the D bits across `n_layers`, and the identity when `D == n_layers`. It raises if
    D > n_layers.
  - `"end"` emits every bit from the final layer with no restriction and no modules. It is a control
    that isolates the cost of the hierarchical head.
  - With `restrict=False` and identical modules, the forward reproduces the original SmolLM3 exactly.
- **`init_head`** sets each internal node's vector to (frequency-weighted mean unembedding of the
  right subtree) minus (the same for the left), and its bias to the log mass ratio. At h=0 the head
  reproduces the unigram prior exactly. `init_prior` keeps only the biases.

### Two ways of fixing tree depth — do not mix them

- `train_smol_tree_full.py`: **the tree governs the model.** The pure Huffman code sets D, and the
  model gets D layers. There is no smoothing.
- `finetune_smol_tree.py` (`codes_within`): the base's layer count is fixed, so the counts get the
  **smallest additive smoothing** (0, 1, 2, 4, …) whose Huffman depth fits.

Tokens that never occur enter the tree with weight 1. `build_tree.py` writes JSON with `vocab`,
`depth`, `counts` and `codes` (`load_tree` validates them). `train_smol_tree_full` and
`attention_matrix --tree` consume it.

### Optimizer: Muon, one matrix per module (`train_smol_tree_full` only)

`make_optimizers` returns two optimizers, and the loop, the LR schedule and the checkpoint all go
over both:
- **Muon** (`PerModuleMuon`) takes every `ModuleLinear` weight.
- **AdamW** (betas 0.9/0.95) takes the rest: `embed` (also the unembedding), the hierarchical head
  (`node_weight`, `node_bias`), `emit_norm` and the RMSNorm gains. PyTorch's own Muon docs put
  embeddings, heads and vectors on AdamW.

`finetune_smol_tree.py` and `copy_task.py` still use plain AdamW.

- **Each module is its own matrix.** `ModuleLinear.weight` is `(modules, d_in, d_out)`, and
  `torch.optim.Muon` refuses `ndim != 2`.
  - `PerModuleMuon` subclasses `torch.optim.Muon` and inherits its `step()` and its math. It
    overrides only `_init_group`, which hands that math one 2D *view* per module of the param,
    the grad and the 3D momentum buffer.
  - The modules run on disjoint tokens. Orthogonalizing the stacked `(modules*d_in, d_out)` matrix
    would couple their updates, and a test asserts that it gives a different result.
  - Use `view`, never `reshape`/`clone`: the update is in place, so a copy would silently drop it.
- **It leans on two private details of torch's Muon:**
  - `step()` calls `_init_group(group, params, grads, bufs)` and then the functional `muon`.
  - `__init__` refuses non-2D params, so `PerModuleMuon` validates the options on a throwaway 1×1
    `Muon` and then calls `Optimizer.__init__` itself.

  Tests assert the result is **bitwise** equal to `torch.optim.Muon`, both on plain matrices and
  module by module. Rerun them after every torch upgrade.
- **`adjust_lr_fn="match_rms_adamw"`** (Moonlight) makes Muon's update RMS match AdamW's, so
  `--lr` and `--weight-decay` mean the same thing for both optimizers. It is also symmetric in
  `(A, B)`. The default `"original"` scales by `sqrt(max(1, A/B))`, and on `ModuleLinear`'s
  `(in, out)` layout, the transpose of `nn.Linear`'s, that ratio would come out inverted.
- **Checkpoints are written to `checkpoint.pt.tmp` and renamed**, so a kill mid-write keeps the
  previous one (D = 21: 16 GB, ~20 s to the volume). `tree.json` and `codes.json` are written
  before step 1, so a mid-run `checkpoint.pt` can already be evaluated.
- **Checkpoints now hold `"optimizers"`**, a list with Muon's state first and then AdamW's.
  Checkpoints from before Muon (`"optimizer"`) do not resume.

### FA4 backend support

- **SM90/SM100:** forward and backward.
- **SM8x:** forward only.
- **SM120:** refused, because it has no block-sparse support.
- `fa4` needs `--dtype bf16` and the optional deps `kernels`, `nvidia-cutlass-dsl` and
  `apache-tvm-ffi>=0.1.11`.
- `tools/compilar_fa4.py` compiles the kernel with this `mask_mod` under `FakeTensorMode` without a
  GPU, against `kernels-community` commit `4003e9f`.

## Provenance

`adaptive_huffman.py`, `adaptive_dataset.py` and their tests come unmodified from the MIT
`huffman-coding-website` project. The digest is in `referencias/`. Keep them as-is.
`figuras/diagrama_smoltree/` is the editable source of the README diagram (a Claude design canvas).
