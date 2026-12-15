"""Tests for train_smol_tree_full: end-to-end full training on a tiny local SmolLM3 (no LoRA)."""
import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

import smol_tree  # noqa: E402
import train_smol_tree_full as tf  # noqa: E402
import tree_lm  # noqa: E402
from test_finetune_smol_tree import tiny_setup  # noqa: E402,F401  (fixture do modelo e corpus minusculos)
from test_smol_tree_full import make_base, random_batch, random_counts  # noqa: E402


def run(model_dir, corpus, out_dir, *extra):
    return tf.main(["-m", str(model_dir), "--text-file", str(corpus), "--out-dir", str(out_dir),
                    "--max-docs", "0", "--val-docs", "8", "--seq-len", "16", "--batch", "2", "--steps", "4",
                    "--eval-every", "2", "--warmup", "1", "--device", "cpu", *extra])


def records(capsys):
    return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]


def test_trains_every_parameter_end_to_end(tiny_setup, tmp_path, capsys):
    model_dir, corpus = tiny_setup
    assert run(model_dir, corpus, tmp_path / "out") == 0
    header, *evaluations = records(capsys)

    assert header["from_scratch"] is False and header["params"] == header["trainable_params"]
    assert header["base_layers"] == 20 and header["restrict"] is True
    assert header["layers"] == header["tree_depth"]            # a arvore decide as camadas
    assert header["tree_source"] == "corpus" and len(header["layer_map"]) == header["layers"]
    assert math.isfinite(header["baseline_nll"]) and header["dtype"] == "fp32" and header["attention"] == "dense"
    assert [e["step"] for e in evaluations] == [0, 2, 4]
    assert all(math.isfinite(e["val_nll"]) for e in evaluations)

    state = torch.load(tmp_path / "out" / "model.pt")
    q_weights = [v for k, v in state.items() if k.endswith(".q.weight")]
    assert len(q_weights) == header["layers"] and q_weights[-1].shape[0] == 2   # dois modulos reais nas camadas com caminho
    tree = json.loads((tmp_path / "out" / "tree.json").read_text())
    assert tree["depth"] == header["tree_depth"] and "counts" in tree
    assert not any("lora" in key for key in state)
    codes = json.loads((tmp_path / "out" / "codes.json").read_text())
    assert len(codes["codes"]) == header["vocab"]


def test_the_attention_option_reaches_the_model(tiny_setup, tmp_path, capsys, monkeypatch):
    model_dir, corpus = tiny_setup
    chosen = []
    original = tf.smol_tree.SmolTreeFull.set_attention
    monkeypatch.setattr(tf.smol_tree.SmolTreeFull, "set_attention",
                        lambda self, backend="dense", **options: chosen.append(backend) or original(self, backend, **options))
    run(model_dir, corpus, tmp_path / "out", "--steps", "0", "--attention", "dense")
    assert chosen == ["dense"]


def test_from_scratch_starts_at_the_unigram_prior(tiny_setup, tmp_path, capsys):
    model_dir, corpus = tiny_setup
    run(model_dir, corpus, tmp_path / "out", "--from-scratch")
    header, first, *_ = records(capsys)

    assert header["from_scratch"] is True
    assert 0 < first["val_nll"] < 8


def test_ablation_and_memory_flags_run(tiny_setup, tmp_path, capsys):
    model_dir, corpus = tiny_setup
    run(model_dir, corpus, tmp_path / "out", "--no-restrict", "--emit", "end", "--grad-checkpoint", "--accum", "2")
    header, *evaluations = records(capsys)

    assert header["restrict"] is False and header["emit"] == "end" and header["emit_layers"][-1] == header["layers"]
    assert len(evaluations) == 3 and all(math.isfinite(e["val_nll"]) for e in evaluations)


def test_rejects_invalid_arguments(tiny_setup, tmp_path):
    model_dir, corpus = tiny_setup
    with pytest.raises(SystemExit) as excinfo:
        run(model_dir, corpus, tmp_path / "out", "--accum", "0")
    assert excinfo.value.code == 2


@pytest.mark.parametrize("extra, message", [(["--attention", "fa4"], "bf16"),
                                            (["--attention", "fa4", "--dtype", "bf16"], "CUDA"),
                                            (["--attention", "flex"], "CUDA")])
def test_sparse_attention_backends_need_cuda_and_fa4_needs_bf16(tiny_setup, tmp_path, capsys, extra, message):
    model_dir, corpus = tiny_setup
    with pytest.raises(SystemExit) as excinfo:
        run(model_dir, corpus, tmp_path / "out", *extra)
    assert excinfo.value.code == 2
    assert message in capsys.readouterr().err


def test_resume_continues_exactly_where_it_stopped(tiny_setup, tmp_path, capsys):
    model_dir, corpus = tiny_setup
    run(model_dir, corpus, tmp_path / "straight", "--steps", "6", "--eval-every", "3")
    straight = records(capsys)

    run(model_dir, corpus, tmp_path / "split", "--steps", "6", "--eval-every", "3", "--stop-at", "3")
    first = records(capsys)
    assert (tmp_path / "split" / "checkpoint.pt").exists() and not (tmp_path / "split" / "model.pt").exists()
    assert (tmp_path / "split" / "tree.json").exists()        # o checkpoint do meio do treino ja e avaliavel
    assert not list((tmp_path / "split").glob("*.tmp"))        # a gravacao atomica nao deixa restos
    assert [r["step"] for r in first[1:]] == [0, 3]

    run(model_dir, corpus, tmp_path / "split", "--steps", "6", "--eval-every", "3", "--resume")
    resumed = records(capsys)
    assert [r["step"] for r in resumed[1:]] == [6]            # nao refaz a avaliacao do passo 0
    assert resumed[-1]["val_nll"] == pytest.approx(straight[-1]["val_nll"], abs=1e-4)
    assert (tmp_path / "split" / "model.pt").exists()


def test_uses_a_prebuilt_tree_and_derives_the_layers_from_it(tiny_setup, tmp_path, capsys):
    import build_tree

    model_dir, corpus = tiny_setup
    vocab = transformers.AutoConfig.from_pretrained(str(model_dir)).vocab_size
    tree = build_tree.build([1] * vocab)                       # arvore diferente da que o corpus daria: balanceada
    (tmp_path / "tree.json").write_text(json.dumps(tree))

    run(model_dir, corpus, tmp_path / "from_corpus", "--from-scratch")
    corpus_header = records(capsys)[0]
    run(model_dir, corpus, tmp_path / "from_file", "--tree", str(tmp_path / "tree.json"), "--from-scratch")
    header = records(capsys)[0]

    assert header["tree_source"] == "file" and header["tree_depth"] == tree["depth"] == 9      # ceil(log2 300)
    assert header["layers"] == tree["depth"] != header["base_layers"] and header["layer_map"] is None
    assert corpus_header["tree_depth"] != header["tree_depth"]                                  # o arquivo mandou, nao o corpus
    assert json.loads((tmp_path / "from_file" / "tree.json").read_text())["codes"] == tree["codes"]


def test_rejects_a_tree_for_another_vocabulary(tiny_setup, tmp_path):
    model_dir, corpus = tiny_setup
    (tmp_path / "tree.json").write_text(json.dumps({"vocab": 4, "depth": 2, "counts": [1, 1, 1, 1],
                                                    "codes": ["00", "01", "10", "11"]}))
    with pytest.raises(SystemExit) as excinfo:
        run(model_dir, corpus, tmp_path / "out", "--tree", str(tmp_path / "tree.json"))
    assert excinfo.value.code == 1


# --- otimizador: Muon nas matrizes das camadas, AdamW no resto ---------------------------------

MUON = {"lr": 0.02, "weight_decay": 0.1, "adjust_lr_fn": "match_rms_adamw"}


def test_per_module_muon_is_torch_muon_on_plain_matrices():
    generator = torch.Generator().manual_seed(0)
    start = torch.randn(6, 4, generator=generator)
    ours, reference = torch.nn.Parameter(start.clone()), torch.nn.Parameter(start.clone())
    optimizer, torch_muon = tf.PerModuleMuon([ours], **MUON), torch.optim.Muon([reference], **MUON)
    for _ in range(3):
        grad = torch.randn(6, 4, generator=generator)
        ours.grad, reference.grad = grad.clone(), grad.clone()
        optimizer.step()
        torch_muon.step()

    assert torch.equal(ours, reference)


def test_per_module_muon_orthogonalizes_each_module_as_its_own_matrix():
    """Each module of a (modules, d_in, d_out) weight takes torch.optim.Muon's step on that matrix alone."""
    generator = torch.Generator().manual_seed(0)
    start = torch.randn(2, 6, 4, generator=generator)
    stacked = torch.nn.Parameter(start.clone())
    alone = [torch.nn.Parameter(start[m].clone()) for m in range(2)]
    joint = torch.nn.Parameter(start.reshape(12, 4).clone())       # os dois modulos como uma matriz so
    optimizers = [tf.PerModuleMuon([stacked], **MUON), torch.optim.Muon(alone, **MUON), torch.optim.Muon([joint], **MUON)]
    for _ in range(3):
        grad = torch.randn(2, 6, 4, generator=generator)
        stacked.grad, joint.grad = grad.clone(), grad.reshape(12, 4).clone()
        for m, p in enumerate(alone):
            p.grad = grad[m].clone()
        for optimizer in optimizers:
            optimizer.step()

    assert all(torch.equal(stacked[m], alone[m]) for m in range(2))
    assert optimizers[0].state[stacked]["momentum_buffer"].shape == stacked.shape
    assert not torch.allclose(stacked, joint.view(2, 6, 4), atol=1e-3)   # ortogonalizar junto e outra conta


def test_per_module_muon_refuses_vectors_and_validates_options_like_torch():
    with pytest.raises(ValueError, match="matrizes"):
        tf.PerModuleMuon([torch.nn.Parameter(torch.zeros(3))])
    with pytest.raises(ValueError):
        tf.PerModuleMuon([torch.nn.Parameter(torch.zeros(2, 3, 4))], lr=-1.0)


def test_muon_takes_the_layer_matrices_and_adamw_everything_else():
    spec = tree_lm.TreeSpec.from_counts(random_counts(24))
    model = smol_tree.SmolTreeFull.from_base(make_base(spec.vocab, spec.layers + 2), spec)
    muon, adamw = tf.make_optimizers(model, lr=1e-3, weight_decay=0.1)
    in_muon = {id(p) for group in muon.param_groups for p in group["params"]}
    in_adamw = {id(p) for group in adamw.param_groups for p in group["params"]}

    assert in_muon == {id(m.weight) for m in model.modules() if isinstance(m, tree_lm.ModuleLinear)}
    assert len(in_muon) == 7 * model.n_layers and all(p.ndim == 3 for group in muon.param_groups for p in group["params"])
    assert in_adamw == {id(p) for p in model.parameters()} - in_muon
    assert {id(model.embed.weight), id(model.node_weight), id(model.node_bias)} <= in_adamw
    assert muon.defaults["adjust_lr_fn"] == "match_rms_adamw" and muon.defaults["weight_decay"] == 0.1
    assert [group["weight_decay"] for group in adamw.param_groups] == [0.1, 0.0]
    assert all(p.ndim < 2 for p in adamw.param_groups[1]["params"])     # vieses e ganhos sem decaimento


def test_muon_and_adamw_train_the_model_and_separate_the_modules():
    counts = random_counts(24)
    spec = tree_lm.TreeSpec.from_counts(counts)
    model = smol_tree.SmolTreeFull.from_base(make_base(spec.vocab, spec.layers + 2), spec)
    model.init_head(counts)
    sequence = random_batch(spec, batch=4, length=13, seed=3)[0]
    tokens, targets = sequence[:, :-1], sequence[:, 1:]
    optimizers = tf.make_optimizers(model, lr=3e-3, weight_decay=0.0)
    first = model.loss(tokens, targets).item()
    for _ in range(40):
        for optimizer in optimizers:
            optimizer.zero_grad()
        loss = model.loss(tokens, targets)
        loss.backward()
        for optimizer in optimizers:
            optimizer.step()

    assert loss.item() < 0.8 * first
    # primeira camada com dois modulos (comecam como copias): os dois recebem tokens neste lote
    layer = next(layer for layer in model.layers if layer.q.weight.shape[0] == 2)
    assert not torch.equal(layer.q.weight[0], layer.q.weight[1])


def test_val_docs_zero_trains_on_everything_and_evaluates_on_the_training_text(tiny_setup, tmp_path, capsys):
    model_dir, corpus = tiny_setup
    run(model_dir, corpus, tmp_path / "held_out")
    held_out = records(capsys)[0]
    run(model_dir, corpus, tmp_path / "memorize", "--val-docs", "0")
    header, *evaluations = records(capsys)

    assert header["memorize"] is True and held_out["memorize"] is False
    assert header["val_tokens"] == header["train_tokens"] == held_out["train_tokens"] + held_out["val_tokens"]
    assert len(evaluations) == 3 and all(math.isfinite(e["val_nll"]) for e in evaluations)


def test_spread_eval_windows_cover_the_whole_stream():
    import finetune_smol_tree as ft

    stream = torch.arange(1001)
    first = ft.eval_windows(stream, 10, 4, "cpu", max_windows=8)
    spread = ft.eval_windows(stream, 10, 4, "cpu", max_windows=8, spread=True)
    starts = [int(row[0]) for tokens, _ in spread for row in tokens]

    assert [int(row[0]) for tokens, _ in first for row in tokens] == list(range(0, 80, 10))
    assert starts == [0, 120, 250, 370, 500, 620, 750, 870]          # 100 janelas, 8 igualmente espacadas
    assert all(torch.equal(targets, tokens + 1) for tokens, targets in spread)


# --- treino nos shards .u32 do tokenizar_shards.py (dados_shards) -----------------------------

@pytest.fixture(scope="module")
def shard_setup(tiny_setup, tmp_path_factory):
    """The tiny corpus the way tokenizar_shards writes it: two training shards, a held-out one, their list and tree."""
    import build_tree
    import tokenizar_shards as ts

    model_dir, corpus = tiny_setup
    root = tmp_path_factory.mktemp("shards")
    tok = transformers.AutoTokenizer.from_pretrained(model_dir)
    texts = [doc for doc in corpus.read_text().split("\n\n") if doc]
    for name, docs in (("a", texts[:24]), ("b", texts[24:48]), ("val", texts[48:])):
        ts.tokenizar(tok, docs)[0].tofile(root / f"{name}.u32")
    (root / "lista").write_text(f"{root / 'a.u32'}\n# comentario\n{root / 'b.u32'}\n")
    train = np.concatenate([np.fromfile(root / f"{name}.u32", dtype=np.uint32) for name in "ab"])
    vocab = transformers.AutoConfig.from_pretrained(str(model_dir)).vocab_size
    (root / "tree.json").write_text(json.dumps(build_tree.build(np.bincount(train, minlength=vocab).tolist())))
    return model_dir, root


def run_shards(model_dir, root, out_dir, *extra):
    return tf.main(["-m", str(model_dir), "--shards", str(root / "lista"), "--val-shard", str(root / "val.u32"),
                    "--tree", str(root / "tree.json"), "--out-dir", str(out_dir), "--seq-len", "16", "--batch", "2",
                    "--steps", "4", "--eval-every", "2", "--warmup", "1", "--device", "cpu", *extra])


def test_trains_on_shards_and_evaluates_on_the_held_out_shard(shard_setup, tmp_path, capsys):
    model_dir, root = shard_setup
    sizes = {name: np.fromfile(root / f"{name}.u32", dtype=np.uint32).size for name in ("a", "b", "val")}

    assert run_shards(model_dir, root, tmp_path / "out") == 0
    header, *evaluations = records(capsys)

    assert header["data"] == "shards" and header["memorize"] is False
    assert header["train_tokens"] == sizes["a"] + sizes["b"] and header["val_tokens"] == sizes["val"]
    assert header["windows_per_epoch"] == (sizes["a"] - 1) // 16 + (sizes["b"] - 1) // 16
    assert [e["step"] for e in evaluations] == [0, 2, 4] and all(math.isfinite(e["val_nll"]) for e in evaluations)
    assert [e["tokens"] for e in evaluations[1:]] == [2 * 2 * 16, 4 * 2 * 16]          # passos x lote x seq_len
    assert all(e["tok_s"] > 0 for e in evaluations[1:]) and "tokens" not in evaluations[0]
    assert (tmp_path / "out" / "model.pt").exists()


def test_shards_resume_from_the_windows_already_used(shard_setup, tmp_path, capsys):
    model_dir, root = shard_setup
    run_shards(model_dir, root, tmp_path / "straight", "--steps", "6", "--eval-every", "3")
    straight = records(capsys)
    run_shards(model_dir, root, tmp_path / "split", "--steps", "6", "--eval-every", "3", "--stop-at", "3")
    capsys.readouterr()
    assert torch.load(tmp_path / "split" / "checkpoint.pt", map_location="cpu")["windows"] == 3 * 2

    run_shards(model_dir, root, tmp_path / "split", "--steps", "6", "--eval-every", "3", "--resume")
    resumed = records(capsys)
    assert [r["step"] for r in resumed[1:]] == [6]
    assert resumed[-1]["val_nll"] == pytest.approx(straight[-1]["val_nll"], abs=1e-4)
    assert resumed[-1]["tokens"] == straight[-1]["tokens"] == 6 * 2 * 16


def test_shards_need_a_tree_and_a_held_out_shard_and_exclude_text(shard_setup, tmp_path):
    model_dir, root = shard_setup
    common = ["-m", str(model_dir), "--out-dir", str(tmp_path / "out"), "--device", "cpu"]
    shards, val, tree = ("--shards", str(root / "lista")), ("--val-shard", str(root / "val.u32")), ("--tree", str(root / "tree.json"))
    for extra in ((*shards, *val), (*shards, *tree), (*val, *tree), (*shards, *val, *tree, "--text-file", str(root / "lista"))):
        with pytest.raises(SystemExit) as excinfo:
            tf.main([*common, *extra])
        assert excinfo.value.code == 2

    (tmp_path / "lista").write_text(str(tmp_path / "nao_existe.u32"))
    with pytest.raises(SystemExit) as excinfo:
        tf.main([*common, "--shards", str(tmp_path / "lista"), *val, *tree])
    assert excinfo.value.code == 1


# --- agenda da LR e copias dos pesos -----------------------------------------------------------

def test_cosine_schedule_is_unchanged_and_wsd_holds_then_decays_linearly():
    for step in range(1, 101):
        progress = step / 100
        assert tf.lr_scale(step, 100, 10, 0.1) == min(1.0, step / 10) * (0.1 + (1 - 0.1) * 0.5 * (1 + math.cos(math.pi * progress)))

    wsd = [tf.lr_scale(step, 100, 10, 0.1, "wsd", 0.2) for step in range(1, 101)]
    assert wsd[:10] == pytest.approx([step / 10 for step in range(1, 11)])          # aquecimento
    assert wsd[9:80] == [1.0] * 71                                                  # constante ate o passo 80
    assert wsd[80:] == pytest.approx([1 - 0.9 * k / 20 for k in range(1, 21)])     # reta ate min_lr_ratio
    assert wsd[-1] == pytest.approx(0.1)


def test_wsd_extends_the_run_without_touching_the_steps_already_trained():
    assert all(tf.lr_scale(step, 100, 10, 0.1, "wsd", 0.2) == tf.lr_scale(step, 500, 10, 0.1, "wsd", 0.2)
               for step in range(1, 81))
    assert tf.lr_scale(90, 100, 10, 0.1, "wsd", 0.0) == 1.0                          # sem queda: constante ate o fim


def test_snapshots_keep_only_the_weights_every_n_steps(tiny_setup, tmp_path, capsys):
    model_dir, corpus = tiny_setup
    run(model_dir, corpus, tmp_path / "out", "--snapshot-every", "2", "--schedule", "wsd", "--decay-frac", "0.5")
    out = tmp_path / "out"

    assert sorted(path.name for path in out.glob("pesos_passo*.pt")) == ["pesos_passo0000002.pt", "pesos_passo0000004.pt"]
    final, last = torch.load(out / "model.pt", map_location="cpu"), torch.load(out / "pesos_passo0000004.pt", map_location="cpu")
    assert last.keys() == final.keys() and all(torch.equal(last[name], final[name]) for name in final)
    assert not list(out.glob("*.tmp"))
    assert records(capsys)[0]["schedule"] == "wsd"
