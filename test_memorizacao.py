"""Tests for tools/memorizacao.py: per-token NLL alignment, verse bookkeeping, prompts and the end-to-end report."""
import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

import finetune_smol_tree as ft  # noqa: E402
import train_smol_tree_full as tf  # noqa: E402
from test_finetune_smol_tree import WORDS, tiny_setup  # noqa: E402,F401  (fixture do modelo e corpus minusculos)

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("memorizacao", ROOT / "tools" / "memorizacao.py")
mem = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mem)


class EchoTargets:
    """token_nll returns the target ids themselves, so nll[i] must come out equal to stream[i]."""

    def token_nll(self, tokens, targets):
        return targets.float()


class ContextLength:
    """token_nll returns how many tokens of context each position had inside its window."""

    def token_nll(self, tokens, targets):
        return torch.arange(1, tokens.shape[1] + 1, dtype=torch.float).expand(tokens.shape[0], -1)


@pytest.mark.parametrize("n, seq_len", [(5, 8), (41, 8), (45, 8), (44, 7), (200, 16)])
def test_nll_per_token_scores_every_target_at_its_own_position(n, seq_len):
    stream = torch.arange(n) * 3 + 1
    nll = mem.nll_por_token(EchoTargets(), stream, seq_len, batch=3, device="cpu")

    assert torch.isnan(nll[0]) and not torch.isnan(nll[1:]).any()
    assert torch.equal(nll[1:], stream[1:].float())


@pytest.mark.parametrize("n, seq_len", [(41, 8), (45, 8), (44, 7), (200, 16)])
def test_nll_per_token_gives_every_later_token_at_least_half_a_window_of_context(n, seq_len):
    context = mem.nll_por_token(ContextLength(), torch.arange(n), seq_len, batch=2, device="cpu")

    assert torch.equal(context[1:seq_len + 1], torch.arange(1, seq_len + 1, dtype=torch.float))   # inicio do corpus
    assert (context[seq_len + 1:] >= seq_len // 2 + 1).all()


def tiny_bible(path, chapters=4, verses=5, words=6):
    docs = ["\n".join(f"Livro {c}:{v} " + " ".join(WORDS[(c * 7 + v * 3 + j) % len(WORDS)] for j in range(words)) + "."
                      for v in range(1, verses + 1))
            for c in range(1, chapters + 1)]
    path.write_text("\n\n".join(docs), encoding="utf-8")
    return docs


def test_lines_per_token_follow_the_training_stream(tiny_setup, tmp_path):
    model_dir, _ = tiny_setup
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(model_dir))
    docs = tiny_bible(tmp_path / "biblia.txt", chapters=3, verses=4)
    ids, line_of_token, lines, openings = mem.linhas_por_token(tokenizer, docs)

    assert ids == ft.tokenize(tokenizer, docs)
    assert lines == [line for doc in docs for line in doc.split("\n")]
    assert openings == {0, 4, 8}
    for index, line in enumerate(lines):          # os tokens de cada linha decodificam nela (mais o \n ou o EOS)
        text = tokenizer.decode([t for t, owner in zip(ids, line_of_token) if owner == index])
        assert text.replace("<eos>", "").strip() == line


def test_context_prompt_is_the_training_text_right_before_the_verse(tiny_setup, tmp_path):
    model_dir, _ = tiny_setup
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(model_dir))
    docs = tiny_bible(tmp_path / "biblia.txt", chapters=3, verses=4)
    ids, _, lines, openings = mem.linhas_por_token(tokenizer, docs)

    for i in range(1, len(lines)):
        reference, verse, prompts = mem.prompts_do_versiculo(tokenizer, lines, openings, i)
        assert reference + " " + verse == lines[i]
        assert prompts["so_referencia"][0] == tokenizer.eos_token_id
        follow = tokenizer(" " + verse, add_special_tokens=False)["input_ids"]
        expected = prompts["com_contexto"] + follow
        assert any(ids[p:p + len(expected)] == expected for p in range(len(ids))), lines[i]


def train_tiny(model_dir, corpus, out_dir, *extra):
    return tf.main(["-m", str(model_dir), "--text-file", str(corpus), "--out-dir", str(out_dir),
                    "--max-docs", "0", "--max-chars", "0", "--val-docs", "0", "--seq-len", "16", "--batch", "2",
                    "--steps", "2", "--eval-every", "2", "--warmup", "1", "--device", "cpu", *extra])


def records(text):
    return [json.loads(line) for line in text.splitlines() if line.startswith("{")]


def test_reports_coverage_and_generation_on_the_training_corpus(tiny_setup, tmp_path, capsys):
    model_dir, _ = tiny_setup
    tiny_bible(tmp_path / "biblia.txt")
    train_tiny(model_dir, tmp_path / "biblia.txt", tmp_path / "run")
    header = records(capsys.readouterr().out)[0]

    assert mem.main(["--out-dir", str(tmp_path / "run"), "--text-file", str(tmp_path / "biblia.txt"),
                     "-m", str(model_dir), "--seq-len", "16", "--batch", "4", "--verses", "3"]) == 0
    captured = capsys.readouterr()
    summary, by_book, *_, generation = records(captured.out)

    assert summary["corpus_do_treino"] is True and "aviso" not in captured.err
    assert summary["tokens"] == header["train_tokens"] - 1 and summary["linhas"] == 20
    assert 0 <= summary["linhas_exatas"] <= summary["tokens_p_maior_0_5"] <= 1
    assert list(by_book["por_livro_pior_primeiro"]) == ["Livro"]
    assert generation["com_contexto"]["versiculos"] == generation["so_referencia"]["versiculos"] == 3


def test_warns_when_the_run_trained_on_other_text(tiny_setup, tmp_path, capsys):
    model_dir, _ = tiny_setup
    tiny_bible(tmp_path / "biblia.txt")
    train_tiny(model_dir, tmp_path / "biblia.txt", tmp_path / "run", "--max-chars", "60")   # corta cada capitulo
    capsys.readouterr()

    mem.main(["--out-dir", str(tmp_path / "run"), "--text-file", str(tmp_path / "biblia.txt"),
              "-m", str(model_dir), "--seq-len", "16", "--verses", "0"])
    captured = capsys.readouterr()

    assert records(captured.out)[0]["corpus_do_treino"] is False
    assert "--max-chars 0" in captured.err


def test_text_without_verse_references_skips_generation(tiny_setup, tmp_path, capsys):
    model_dir, corpus = tiny_setup                 # prosa sem "C:V": as medidas por token e por linha valem
    train_tiny(model_dir, corpus, tmp_path / "run")
    capsys.readouterr()

    assert mem.main(["--out-dir", str(tmp_path / "run"), "--text-file", str(corpus),
                     "-m", str(model_dir), "--seq-len", "16", "--verses", "5"]) == 0
    captured = capsys.readouterr()
    assert records(captured.out)[0]["corpus_do_treino"] is True
    assert not any("com_contexto" in record for record in records(captured.out))
