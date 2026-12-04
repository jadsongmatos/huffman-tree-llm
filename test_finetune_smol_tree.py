"""Tests for finetune_smol_tree: layer-limited Huffman codes, tokenization and the CLI end to end (tiny local model)."""
import json
import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

import finetune_smol_tree as ft  # noqa: E402

WORDS = ("no principio Deus criou os ceus e a terra a terra era sem forma e vazia havia trevas sobre a face do abismo "
         "e o espirito de Deus se movia sobre a face das aguas disse Deus haja luz e houve luz").split()


def make_corpus(path, docs: int = 60) -> None:
    lines = []
    for i in range(docs):
        words = [WORDS[(i * 7 + j * 3) % len(WORDS)] for j in range(18 + i % 5)]
        lines.append(" ".join(words) + ".")
    path.write_text("\n\n".join(lines), encoding="utf-8")


@pytest.fixture(scope="module")
def tiny_setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny")
    corpus = root / "corpus.txt"
    make_corpus(corpus)
    texts = corpus.read_text().split("\n\n")
    tok = tokenizers.Tokenizer(tokenizers.models.BPE())
    tok.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = tokenizers.decoders.ByteLevel()
    trainer = tokenizers.trainers.BpeTrainer(vocab_size=300, initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet(),
                                             special_tokens=["<eos>"], show_progress=False)
    tok.train_from_iterator(texts, trainer)
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<eos>")
    config = transformers.SmolLM3Config(
        vocab_size=tok.get_vocab_size(), hidden_size=32, intermediate_size=64, num_hidden_layers=20,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128, no_rope_layer_interval=4,
        tie_word_embeddings=True, pad_token_id=0, bos_token_id=None, eos_token_id=fast.eos_token_id)
    torch.manual_seed(0)
    model_dir = root / "model"
    transformers.SmolLM3ForCausalLM(config).save_pretrained(model_dir)
    fast.save_pretrained(model_dir)
    return model_dir, corpus


def run(model_dir, corpus, out_dir, *extra):
    return ft.main(["-m", str(model_dir), "--text-file", str(corpus), "--out-dir", str(out_dir),
                    "--max-docs", "0", "--val-docs", "8", "--seq-len", "16", "--batch", "2", "--steps", "4",
                    "--eval-every", "2", "--warmup", "1", "--rank", "2", "--device", "cpu", "--dtype", "fp32", *extra])


# --- codes_within --------------------------------------------------------------------

def test_codes_within_keeps_plain_huffman_when_it_fits():
    codes, smoothed, smoothing = ft.codes_within([5] * 16, max_layers=10)

    assert smoothing == 0 and smoothed == [5] * 16
    assert {len(code) for code in codes} == {4}


def test_codes_within_smooths_until_the_depth_fits():
    counts = [2 ** (24 - i // 2) for i in range(48)]          # cauda muito inclinada: Huffman fundo
    deep, _, _ = ft.codes_within(counts, max_layers=99)
    limited, smoothed, smoothing = ft.codes_within(counts, max_layers=12)

    assert max(map(len, deep)) > 12
    assert max(map(len, limited)) <= 12 and smoothing > 0
    assert smoothed == [c + smoothing for c in counts]


def test_codes_within_rejects_a_limit_below_a_balanced_tree():
    with pytest.raises(ValueError):
        ft.codes_within([1] * 64, max_layers=5)               # 64 tokens exigem 6 niveis


# --- tokenize -------------------------------------------------------------------------

def test_tokenize_appends_the_end_of_document_token():
    class Tok:
        eos_token_id = 99

        def __call__(self, texts, add_special_tokens=False):
            return {"input_ids": [[len(t), len(t) + 1] for t in texts]}

    assert ft.tokenize(Tok(), ["ab", "abc"]) == [2, 3, 99, 3, 4, 99]


# --- CLI de ponta a ponta ----------------------------------------------------------------

def test_cli_runs_end_to_end_on_a_tiny_local_model(tiny_setup, tmp_path, capsys):
    model_dir, corpus = tiny_setup
    assert run(model_dir, corpus, tmp_path / "out") == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    header, evaluations = lines[0], lines[1:]

    assert header["layers"] == 20 and header["tree_depth"] <= 20
    assert header["emit_layers"][-1] == 20 and header["restrict"] is True
    assert math.isfinite(header["baseline_nll"]) and header["baseline_ppl"] > 1
    assert [e["step"] for e in evaluations] == [0, 2, 4]
    assert all(math.isfinite(e["val_nll"]) for e in evaluations)

    adapter = torch.load(tmp_path / "out" / "adapter.pt")
    assert adapter and all(name.startswith(("lora.", "node_", "emit_norm")) for name in adapter)
    codes = json.loads((tmp_path / "out" / "codes.json").read_text())
    assert len(codes["codes"]) == 300 or len(codes["codes"]) == header["vocab"]


def test_cli_reports_the_unrestricted_ablation(tiny_setup, tmp_path, capsys):
    model_dir, corpus = tiny_setup
    run(model_dir, corpus, tmp_path / "out", "--no-restrict", "--freeze-head")

    assert json.loads(capsys.readouterr().out.splitlines()[0])["restrict"] is False


def test_cli_rejects_invalid_arguments(tiny_setup, tmp_path):
    model_dir, corpus = tiny_setup
    with pytest.raises(SystemExit) as excinfo:
        ft.main(["-m", str(model_dir), "--text-file", str(corpus), "--steps", "-1"])
    assert excinfo.value.code == 2
