"""Tests for attention_matrix with a tokenizer: build_tree -> tree.json -> figure, offline (tiny local tokenizer).

Same code path as the real run (AutoTokenizer.from_pretrained + build_tree + attention_matrix --tree); only the
vocabulary is small, because the SmolLM3 tokenizer and FineWeb2-HQ live on Hugging Face."""
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")
Image = pytest.importorskip("PIL.Image")
transformers = pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

import attention_matrix as am  # noqa: E402
import build_tree as bt  # noqa: E402
from test_attention_matrix import captured_scale, run_cli, shared_prefix_oracle  # noqa: E402,F401
from test_finetune_smol_tree import tiny_setup  # noqa: E402,F401

LENGTH = 24


@pytest.fixture(scope="module")
def built(tiny_setup, tmp_path_factory):
    """tree.json feito pelo build_tree.py (tokenizador local + corpus local) e um trecho fora da contagem."""
    model_dir, corpus = tiny_setup
    root = tmp_path_factory.mktemp("pipeline")
    tree_path = root / "tree.json"
    assert bt.main(["-t", str(model_dir), "--text-file", str(corpus), "--max-docs", "0", "--val-docs", "8",
                    "-o", str(tree_path)]) == 0
    window = root / "amostra.txt"
    window.write_text(" ".join(corpus.read_text().split("\n\n")[-8:]), encoding="utf-8")   # so os docs de validacao
    return model_dir, tree_path, bt.load_tree(tree_path), window


def test_text_window_is_tokenized_with_the_tokenizer_recorded_in_the_tree(built, tmp_path, capsys, captured_scale):
    model_dir, tree_path, tree, window = built
    out = tmp_path / "real.png"
    code, stdout, stderr = run_cli(["--tree", str(tree_path), "--text-file", str(window), "-t", str(LENGTH),
                                    "-o", str(out)], capsys)

    tokenizer = transformers.AutoTokenizer.from_pretrained(str(model_dir))
    ids = tokenizer(window.read_text(), add_special_tokens=False)["input_ids"]
    case = captured_scale["scale"]
    assert code == 0 and out.exists() and stdout.splitlines() == [str(out.resolve())]
    assert tree["tokenizer"] == str(model_dir) and case.tokenizer == str(model_dir)
    assert case.tokens == ids[:LENGTH] and case.targets == ids[1:LENGTH + 1] and case.window_source == "amostra.txt"
    assert case.codes == tree["codes"] and case.depth == tree["depth"] == max(map(len, tree["codes"]))
    assert case.count.tolist() == shared_prefix_oracle(tree["codes"], case.tokens, case.targets)
    assert f"V={tree['vocab']}, D={tree['depth']}, T={LENGTH}" in stderr and "amostra.txt" not in stdout


def test_window_matches_the_stream_build_tree_counts_with(built):
    """O trecho e tokenizado como o fluxo da contagem (mesmo tokenizador, sem tokens especiais)."""
    import finetune_smol_tree as ft

    model_dir, _, _, window = built
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(model_dir))
    stream = ft.tokenize(tokenizer, [window.read_text()])

    assert am.encode_text(tokenizer, window.read_text()) == stream[:-1]       # ft acrescenta o EOS do documento


def test_every_window_id_belongs_to_the_tree_and_most_were_seen_in_the_corpus(built):
    model_dir, _, tree, window = built
    ids = am.encode_text(am.load_tokenizer(str(model_dir)), window.read_text())

    assert max(ids) < tree["vocab"] and sum(tree["counts"][i] > 0 for i in ids) > 0.9 * len(ids)


def test_start_moves_the_window_over_the_same_stream(built, tmp_path, capsys, captured_scale):
    model_dir, tree_path, _, window = built
    ids = am.encode_text(am.load_tokenizer(str(model_dir)), window.read_text())
    code, _, stderr = run_cli(["--tree", str(tree_path), "--text-file", str(window), "-t", "10", "--start", "30",
                               "-o", str(tmp_path / "x.png")], capsys)

    case = captured_scale["scale"]
    assert code == 0 and case.tokens == ids[30:40] and case.targets == ids[31:41]
    assert "janela a partir do token 30" in stderr


def test_explicit_tokenizer_overrides_the_one_recorded_in_the_tree(built, tmp_path, capsys, captured_scale):
    model_dir, tree_path, tree, window = built
    other = tmp_path / "outra.json"
    other.write_text(json.dumps({**tree, "tokenizer": "nao/existe"}))
    code, _, _ = run_cli(["--tree", str(other), "--text-file", str(window), "--tokenizer", str(model_dir),
                          "-t", "10", "-o", str(tmp_path / "x.png")], capsys)

    assert code == 0 and captured_scale["scale"].tokenizer == "nao/existe"      # a arvore segue registrando o que a construiu


def test_tree_without_a_recorded_tokenizer_asks_for_one(built, tmp_path, capsys):
    _, _, tree, window = built
    bare = tmp_path / "sem_tokenizador.json"
    bare.write_text(json.dumps({key: value for key, value in tree.items() if key != "tokenizer"}))
    code, stdout, stderr = run_cli(["--tree", str(bare), "--text-file", str(window), "-t", "10",
                                    "-o", str(tmp_path / "x.png")], capsys)

    assert code == 1 and stdout == "" and "--tokenizer" in stderr


def test_tokenizer_with_more_ids_than_the_tree_is_rejected(built, tmp_path, capsys):
    model_dir, _, _, window = built
    small = bt.build([5, 3, 2, 1])                                              # arvore de 4 IDs: tokenizador de ~300
    small["tokenizer"] = str(model_dir)
    path = tmp_path / "pequena.json"
    path.write_text(json.dumps(small))
    code, stdout, stderr = run_cli(["--tree", str(path), "--text-file", str(window), "-t", "10",
                                    "-o", str(tmp_path / "x.png")], capsys)

    assert code == 1 and stdout == "" and "tokenizador" in stderr


def test_tree_padded_with_unseen_ids_accepts_the_tokenizer(built, tmp_path, capsys, tiny_setup):
    model_dir, corpus = tiny_setup
    padded = tmp_path / "padded.json"
    assert bt.main(["-t", str(model_dir), "--text-file", str(corpus), "--max-docs", "0", "--val-docs", "8",
                    "--vocab-size", "320", "-o", str(padded)]) == 0
    capsys.readouterr()
    window = built[3]
    code, _, stderr = run_cli(["--tree", str(padded), "--text-file", str(window), "-t", "10",
                               "-o", str(tmp_path / "x.png")], capsys)

    assert code == 0 and "V=320" in stderr


def test_cli_fails_cleanly_when_the_tokenizer_cannot_be_loaded(built, tmp_path, capsys):
    _, tree_path, _, window = built
    code, stdout, stderr = run_cli(["--tree", str(tree_path), "--text-file", str(window), "--tokenizer",
                                    str(tmp_path / "nao_existe"), "-t", "10", "-o", str(tmp_path / "x.png")], capsys)

    assert code == 1 and stdout == "" and stderr.startswith("attention_matrix.py: erro:")


def test_cli_fails_when_the_text_has_fewer_tokens_than_the_window(built, tmp_path, capsys):
    _, tree_path, _, _ = built
    short = tmp_path / "curto.txt"
    short.write_text("no principio")
    code, stdout, stderr = run_cli(["--tree", str(tree_path), "--text-file", str(short), "-t", "10",
                                    "-o", str(tmp_path / "x.png")], capsys)

    assert code == 1 and stdout == "" and "tokens" in stderr


def test_the_figure_of_the_pipeline_paints_every_cell_with_its_ramp_color(built):
    model_dir, _, tree, window = built
    ids = am.encode_text(am.load_tokenizer(str(model_dir)), window.read_text())
    case = am.tree_case(tree, ids[:LENGTH + 1])
    fig, axes = am.build_figure(am.genesis_case(), case)
    colors = am.ramp_colors(case.depth)

    # cada celula e uma unica cor da rampa, e a cor so depende da contagem (nunca do par de tokens)
    mesh = axes["scale"].collections[0]
    values = mesh.get_array().reshape(LENGTH, LENGTH)
    palette = mesh.get_cmap().colors
    assert palette == [am.FUTURE] + colors
    assert (values == case.count.numpy()).all()
