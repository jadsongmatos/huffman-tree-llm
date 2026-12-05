"""Tests for train_smol_tree_full: end-to-end full training on a tiny local SmolLM3 (no LoRA)."""
import json
import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

import train_smol_tree_full as tf  # noqa: E402
from test_finetune_smol_tree import tiny_setup  # noqa: E402,F401  (fixture do modelo e corpus minusculos)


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
