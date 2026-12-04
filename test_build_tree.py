"""Tests for build_tree: the Huffman tree comes only from dataset frequencies (no model, no training)."""
import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

import build_tree as bt  # noqa: E402
import finetune_smol_tree as ft  # noqa: E402
import token_partition  # noqa: E402
import tree_lm  # noqa: E402
from test_finetune_smol_tree import tiny_setup  # noqa: E402,F401


def run(model_dir, corpus, out, *extra):
    return bt.main(["-t", str(model_dir), "--text-file", str(corpus), "--max-docs", "0", "--val-docs", "8",
                    "-o", str(out), *extra])


def test_tree_matches_an_independent_count_and_pure_huffman(tiny_setup, tmp_path, capsys):
    model_dir, corpus = tiny_setup
    assert run(model_dir, corpus, tmp_path / "tree.json") == 0
    assert capsys.readouterr().out.strip() == str((tmp_path / "tree.json").resolve())
    tree = bt.load_tree(tmp_path / "tree.json")

    tokenizer = transformers.AutoTokenizer.from_pretrained(str(model_dir))
    texts = corpus.read_text().split("\n\n")
    expected = torch.bincount(torch.tensor(ft.tokenize(tokenizer, texts[:-8])), minlength=len(tokenizer)).tolist()
    assert tree["counts"] == expected
    assert tree["codes"] == token_partition.huffman_codes(expected)          # Huffman puro, sem suavizacao
    assert tree["depth"] == max(len(code) for code in tree["codes"]) == tree_lm.TreeSpec(tree["codes"]).layers
    assert tree["tokens"] == sum(expected) and tree["vocab"] == len(tokenizer)


def test_tree_is_deterministic_and_needs_no_model(tiny_setup, tmp_path, monkeypatch):
    model_dir, corpus = tiny_setup

    def boom(*args, **kwargs):
        raise AssertionError("o modelo foi carregado")

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", boom)
    run(model_dir, corpus, tmp_path / "a.json")
    run(model_dir, corpus, tmp_path / "b.json")

    assert (tmp_path / "a.json").read_text() == (tmp_path / "b.json").read_text()


def test_vocab_size_pads_with_unseen_tokens(tiny_setup, tmp_path):
    model_dir, corpus = tiny_setup
    run(model_dir, corpus, tmp_path / "tree.json", "--vocab-size", "320")
    tree = bt.load_tree(tmp_path / "tree.json")

    assert tree["vocab"] == 320 and tree["counts"][-20:] == [0] * 20 and all(tree["codes"])


def test_load_tree_rejects_inconsistent_files(tmp_path):
    (tmp_path / "bad.json").write_text(json.dumps({"vocab": 3, "depth": 2, "counts": [1, 2], "codes": ["0", "10", "11"]}))
    with pytest.raises(ValueError):
        bt.load_tree(tmp_path / "bad.json")
    (tmp_path / "short.json").write_text(json.dumps({"vocab": 2}))
    with pytest.raises(ValueError):
        bt.load_tree(tmp_path / "short.json")


def test_rejects_negative_arguments(tiny_setup, tmp_path):
    model_dir, corpus = tiny_setup
    with pytest.raises(SystemExit) as excinfo:
        run(model_dir, corpus, tmp_path / "x.json", "--val-docs", "-1")
    assert excinfo.value.code == 2
