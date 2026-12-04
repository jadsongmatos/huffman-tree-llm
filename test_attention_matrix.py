"""Tests for attention_matrix: per-layer masks of the Huffman-tree LM, summed and drawn as a gradient."""
import json
import math
import random
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")
Image = pytest.importorskip("PIL.Image")

import attention_matrix as am  # noqa: E402
import token_partition  # noqa: E402
from test_token_partition import zipf_counts  # noqa: E402

# Exemplo minusculo conferido a mao (arvore do PNG, 4 camadas).
SANITY_TOKENS = [10, 0, 6, 1]
SANITY_TARGETS = [0, 1, 7, 0]
SANITY_COUNT = [[3, 0, 0, 0], [3, 4, 0, 0], [1, 1, 3, 0], [3, 4, 1, 4]]

# Genesis 1:1: entradas = tokens 0..9, alvos = tokens 1..10. Cada linha foi derivada a mao:
# contagem = 1 + bits em comum entre o codigo do alvo (linha) e o da chave (coluna).
GENESIS_COUNT = [
    [4, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [2, 2, 0, 0, 0, 0, 0, 0, 0, 0],
    [2, 2, 4, 0, 0, 0, 0, 0, 0, 0],
    [2, 2, 3, 3, 0, 0, 0, 0, 0, 0],
    [2, 2, 3, 3, 4, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 3, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 2, 2, 0, 0],
    [1, 1, 1, 1, 1, 1, 2, 2, 3, 0],
    [3, 3, 2, 2, 2, 2, 1, 1, 1, 1],
]


def shared_prefix_oracle(codes, tokens, targets):
    """Contagem esperada so com strings: 1 + bits em comum entre o codigo do alvo e o da chave,
    a profundidade D se for o mesmo token, 0 acima da diagonal."""
    depth = max(len(code) for code in codes)
    rows = []
    for t, target in enumerate(targets):
        row = []
        for s, token in enumerate(tokens):
            if s > t:
                row.append(0)
            elif token == target:
                row.append(depth)
            else:
                a, b = codes[target], codes[token]
                common = 0
                while common < min(len(a), len(b)) and a[common] == b[common]:
                    common += 1
                row.append(common + 1)
        rows.append(row)
    return rows


def zipf_sequence(vocab, length, seed):
    rng = random.Random(seed)
    counts = zipf_counts(vocab)
    codes = token_partition.huffman_codes(counts)
    sequence = rng.choices(range(vocab), weights=counts, k=length + 1)
    return codes, sequence[:-1], sequence[1:]


def make_corpus(seed=0, vocab=40, tokens=600):
    rng = random.Random(seed)
    names = [chr(97 + i // 26) + chr(97 + i % 26) + "x" for i in range(vocab)]      # so letras: contam como prosa
    return " ".join(rng.choices(names, weights=zipf_counts(vocab), k=tokens))


def oklab_lightness(hex_color):
    """OKLab L de um '#rrggbb' (conversao independente da do modulo)."""
    rgb = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    r, g, b = lin
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_, m_, s_ = (math.copysign(abs(v) ** (1 / 3), v) for v in (l, m, s))
    return 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_


def luminance(hex_color):
    rgb = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a, b):
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


# --- as mascaras vem do codigo real do modelo ------------------------------------

def test_png_tree_is_the_eleven_token_genesis_tree():
    assert len(am.PNG_TOKENS) == len(am.PNG_CODES) == 11
    assert token_partition.huffman_codes([1] * 11) == am.PNG_CODES
    assert max(map(len, am.PNG_CODES)) == 4


def test_tree_masks_match_the_hand_checked_example():
    masks = am.layer_masks(am.PNG_CODES, SANITY_TOKENS, SANITY_TARGETS)

    assert masks.dtype == torch.bool and tuple(masks.shape) == (4, 4, 4)
    assert masks.int().tolist() == [
        [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]],   # camada 1: a raiz le tudo
        [[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [1, 1, 0, 1]],
        [[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [1, 1, 0, 1]],
        [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 1, 0, 1]],   # linhas sem chave: o sink absorve
    ]


def test_smol_masks_differ_only_by_the_always_visible_first_position():
    masks = am.layer_masks(am.PNG_CODES, SANITY_TOKENS, SANITY_TARGETS, variant="smol")

    assert masks.int().tolist() == [
        [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]],
        [[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 1]],
        [[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 1]],
        [[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 1]],
    ]


def test_smol_equals_tree_plus_sink_column_on_a_longer_sequence():
    codes, tokens, targets = zipf_sequence(80, 30, seed=3)
    tree = am.layer_masks(codes, tokens, targets, variant="tree")
    smol = am.layer_masks(codes, tokens, targets, variant="smol")

    expected = tree.clone()
    expected[:, :, 0] = True                                     # posicao 0 sempre visivel
    assert torch.equal(smol, expected)


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError):
        am.layer_masks(am.PNG_CODES, SANITY_TOKENS, SANITY_TARGETS, variant="outra")


@pytest.mark.parametrize("tokens,targets", [([], []), ([1, 2], [3]), ([1, 2, 3], [2, 3])])
def test_layer_masks_reject_empty_or_mismatched_sequences(tokens, targets):
    with pytest.raises(ValueError):
        am.layer_masks(am.PNG_CODES, tokens, targets)


# --- a contagem combinada -----------------------------------------------------------

def test_combined_count_of_the_hand_checked_example():
    count = am.combined_count(am.layer_masks(am.PNG_CODES, SANITY_TOKENS, SANITY_TARGETS))
    assert count.tolist() == SANITY_COUNT


def test_smol_count_makes_the_first_column_read_by_every_layer():
    count = am.combined_count(am.layer_masks(am.PNG_CODES, SANITY_TOKENS, SANITY_TARGETS, variant="smol"))
    assert count.tolist() == [[4, 0, 0, 0], [4, 4, 0, 0], [4, 1, 3, 0], [4, 4, 1, 4]]


def test_genesis_matrix_matches_the_rows_derived_by_hand():
    count = am.combined_count(am.layer_masks(am.PNG_CODES, list(range(10)), list(range(1, 11))))
    assert count.tolist() == GENESIS_COUNT


@pytest.mark.parametrize("vocab,length,seed", [(60, 41, 0), (60, 41, 1), (300, 64, 2), (300, 64, 3)])
def test_count_is_one_plus_shared_prefix_bits_on_zipf_trees(vocab, length, seed):
    codes, tokens, targets = zipf_sequence(vocab, length, seed)
    count = am.combined_count(am.layer_masks(codes, tokens, targets))

    assert count.tolist() == shared_prefix_oracle(codes, tokens, targets)


def test_zipf_sequences_exercise_repeated_tokens_and_deep_trees():
    codes, tokens, targets = zipf_sequence(300, 64, seed=2)
    depth = max(map(len, codes))
    repeated = [(t, s) for t in range(64) for s in range(t + 1) if tokens[s] == targets[t]]

    assert depth >= 8 and len(repeated) > 20     # o oraculo acima passa por ramos de verdade


def test_causal_cells_are_read_by_the_root_layer_and_future_cells_by_none():
    codes, tokens, targets = zipf_sequence(120, 50, seed=5)
    count = am.combined_count(am.layer_masks(codes, tokens, targets))
    lower = torch.tril(torch.ones(50, 50, dtype=torch.bool))

    assert (count[lower] >= 1).all()
    assert (count[~lower] == 0).all()
    assert count.max() <= max(map(len, codes))


def test_cells_of_the_same_token_are_read_by_every_layer():
    codes, tokens, targets = zipf_sequence(120, 50, seed=6)
    depth = max(map(len, codes))
    count = am.combined_count(am.layer_masks(codes, tokens, targets))
    same = [(t, s) for t in range(50) for s in range(t + 1) if tokens[s] == targets[t]]

    assert same and all(count[t, s] == depth for t, s in same)


def test_attended_fraction_is_the_share_of_the_dense_causal_attention():
    # linhas somam 4+4+8+10+14+6+9+10+13+18 = 96 de 4 camadas x 55 celulas causais = 220
    assert sum(map(sum, GENESIS_COUNT)) == 96
    assert am.attended_fraction(torch.tensor(GENESIS_COUNT), 4) == pytest.approx(96 / 220)
    dense = torch.tril(torch.full((6, 6), 5))
    assert am.attended_fraction(dense, 5) == pytest.approx(1.0)


# --- o gradiente: escuro = poucas camadas, claro = muitas ---------------------------

def test_ramp_ends_are_the_documented_dark_and_light_steps():
    for levels in (2, 4, 17):
        colors = am.ramp_colors(levels)
        assert colors[0] == "#0e3d7e" and colors[-1] == "#84b9f3"        # degraus 700 e 250


def test_ramp_position_is_logarithmic_in_the_layer_count():
    assert am.ramp_position(1, 17) == 0 and am.ramp_position(17, 17) == 1
    assert am.ramp_position(2, 4) == pytest.approx(0.5)
    # mesma razao de camadas, mesmo passo de cor: 1 -> 2 vale o mesmo que 2 -> 4 e que 4 -> 8
    steps = [am.ramp_position(b, 16) - am.ramp_position(a, 16) for a, b in ((1, 2), (2, 4), (4, 8), (8, 16))]
    assert steps == pytest.approx([0.25] * 4)


def test_ramp_spends_its_range_on_the_low_counts_where_most_cells_are():
    colors = am.ramp_colors(17)
    lightness = [oklab_lightness(color) for color in colors]
    low = lightness[3] - lightness[0]       # contagens 1 -> 4
    high = lightness[16] - lightness[12]    # contagens 13 -> 17

    assert low > 3 * high                   # com rampa linear seriam iguais: 4 degraus cada


def test_four_level_ramp_keeps_steps_clearly_apart():
    lightness = [oklab_lightness(color) for color in am.ramp_colors(4)]
    assert all(b - a >= 0.06 for a, b in zip(lightness, lightness[1:]))   # regra da rampa ordinal


@pytest.mark.parametrize("levels", [2, 3, 4, 8, 14, 17, 21])
def test_ramp_lightness_is_strictly_increasing_with_the_layer_count(levels):
    colors = am.ramp_colors(levels)
    lightness = [oklab_lightness(color) for color in colors]

    assert len(colors) == levels and len(set(colors)) == levels
    assert all(a < b for a, b in zip(lightness, lightness[1:]))


def test_ramp_light_end_clears_two_to_one_against_the_surface():
    assert contrast(am.ramp_colors(17)[-1], am.SURFACE) >= 2.0
    assert contrast(am.FUTURE, am.SURFACE) < 1.2                 # o futuro recua, nao disputa com o claro
    assert contrast(am.FUTURE, am.ramp_colors(17)[-1]) > 1.4     # e nao se confunde com o mais claro


def test_single_level_ramp_is_the_light_end_and_zero_levels_are_rejected():
    assert am.ramp_colors(1) == [am.ramp_colors(2)[-1]]
    with pytest.raises(ValueError):
        am.ramp_colors(0)


@pytest.mark.parametrize("levels", [4, 17])
def test_cell_text_is_readable_on_every_ramp_step(levels):
    for color in am.ramp_colors(levels):
        assert contrast(am.text_color(color), color) >= 4.5


# --- corpus de palavras ---------------------------------------------------------------

def test_word_tokens_lowercase_words_numbers_and_punctuation():
    assert am.word_tokens("Hello, World! It's 42.") == ["hello", ",", "world", "!", "it's", "42", "."]


def test_pick_window_returns_the_first_window_of_prose():
    words = ["(", ")", "=", "-", "-", "a", "b", "c", "d", "e", "f", ";", "g"]

    assert am.pick_window(words, 4) == 5
    assert am.pick_window(words, 6) == 5
    with pytest.raises(ValueError):
        am.pick_window(words, 8)


def test_words_case_builds_the_tree_from_corpus_frequencies():
    text = make_corpus()
    case = am.words_case(text, length=12)
    words = am.word_tokens(text)
    counts = [words.count(word) for word in case.vocab]

    assert len(case.vocab) == len(set(words)) == len(case.codes)
    assert counts == sorted(counts, reverse=True)                # ID 0 = palavra mais frequente
    assert case.codes == token_partition.huffman_codes(counts)
    assert len(case.tokens) == len(case.targets) == 12
    assert case.tokens[1:] == case.targets[:-1]                  # alvo = proximo token
    assert [case.vocab[i] for i in case.tokens + case.targets[-1:]] == words[
        am.pick_window(words, 13):am.pick_window(words, 13) + 13]
    assert tuple(case.count.shape) == (12, 12) and case.depth == max(map(len, case.codes))
    assert case.count.tolist() == shared_prefix_oracle(case.codes, case.tokens, case.targets)


def test_words_case_rejects_a_corpus_that_is_too_short():
    with pytest.raises(ValueError):
        am.words_case("one two three", length=12)


def test_genesis_case_is_the_png_example():
    case = am.genesis_case()

    assert case.depth == 4 and case.tokens == list(range(10)) and case.targets == list(range(1, 11))
    assert case.count.tolist() == GENESIS_COUNT
    assert case.vocab == am.PNG_TOKENS and case.codes == am.PNG_CODES


# --- a imagem codifica a contagem, de fato ----------------------------------------------

def pixel_at(image, fig, ax, row, col, dx=0.15, dy=0.15):
    x, y = ax.transData.transform((col + dx, row + dy))
    return image.getpixel((round(x), round(fig.get_figheight() * fig.dpi - y)))[:3]


def hex_to_rgb(color):
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def close(rgb, expected, tol=3):
    return all(abs(a - b) <= tol for a, b in zip(rgb, hex_to_rgb(expected)))


@pytest.fixture(scope="module")
def drawn(tmp_path_factory):
    genesis = am.genesis_case()
    scale = am.words_case(make_corpus(seed=4), length=14)
    fig, axes = am.build_figure(genesis, scale)
    path = tmp_path_factory.mktemp("fig") / "m.png"
    fig.savefig(path, dpi=fig.dpi)
    return genesis, scale, fig, axes, Image.open(path).convert("RGB")


def test_png_has_the_figure_size(drawn):
    _, _, fig, _, image = drawn
    assert image.size == (round(fig.get_figwidth() * fig.dpi), round(fig.get_figheight() * fig.dpi))


@pytest.mark.parametrize("name,case_index", [("genesis", 0), ("scale", 1)])
def test_every_cell_has_the_ramp_color_of_its_count(drawn, name, case_index):
    case, fig, axes, image = drawn[case_index], drawn[2], drawn[3], drawn[4]
    colors = am.ramp_colors(case.depth)
    length = len(case.tokens)

    for t in range(length):
        for s in range(length):
            pixel = pixel_at(image, fig, axes[name], t, s)
            expected = am.FUTURE if s > t else colors[case.count[t, s].item() - 1]
            assert close(pixel, expected), (name, t, s, pixel, expected)


def test_fewer_layers_are_drawn_darker_than_more_layers(drawn):
    genesis, _, fig, axes, image = drawn
    few = pixel_at(image, fig, axes["genesis"], 5, 0)      # 1 camada
    many = pixel_at(image, fig, axes["genesis"], 4, 4)     # 4 camadas

    assert genesis.count[5, 0] == 1 and genesis.count[4, 4] == 4
    assert sum(few) < sum(many)


def test_layer_minis_paint_the_cells_each_layer_reads(drawn):
    genesis, _, fig, axes, image = drawn
    masks = genesis.masks

    for layer in range(genesis.depth):
        mini = axes["layers"][layer]
        for t in range(10):
            for s in range(10):
                expected = am.READ if masks[layer, t, s] else am.FUTURE
                assert close(pixel_at(image, fig, mini, t, s), expected), (layer, t, s)


def test_figure_does_not_depend_on_pyplot_state():
    import sys

    sys.modules.pop("matplotlib.pyplot", None)
    assert "matplotlib.pyplot" not in sys.modules
    am.build_figure(am.genesis_case(), am.words_case(make_corpus(seed=4), length=10))
    assert "matplotlib.pyplot" not in sys.modules


# --- CLI ---------------------------------------------------------------------------------

def run_cli(argv, capsys):
    code = am.main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def corpus_file(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_text(make_corpus(seed=7))
    return path


def test_cli_writes_the_png_and_reports(corpus_file, tmp_path, capsys):
    out = tmp_path / "matriz.png"
    code, stdout, stderr = run_cli(["--text-file", str(corpus_file), "-t", "12", "-o", str(out)], capsys)

    assert code == 0 and out.exists() and Image.open(out).size[0] > 1000
    assert stdout.splitlines() == [str(out.resolve())]
    assert "painel A" in stderr and "D=4" in stderr and "43.6%" in stderr
    assert "painel B" in stderr and "T=12" in stderr


def test_cli_smol_variant_marks_the_sink_in_the_report(corpus_file, tmp_path, capsys):
    out = tmp_path / "smol.png"
    code, _, stderr = run_cli(["--text-file", str(corpus_file), "-t", "12", "--variant", "smol", "-o", str(out)], capsys)

    assert code == 0 and out.exists() and "sink" in stderr


def test_cli_help_exits_zero():
    with pytest.raises(SystemExit) as excinfo:
        am.main(["--help"])
    assert excinfo.value.code == 0


@pytest.mark.parametrize("argv", [["-t", "1"], ["-t", "0"], ["-t", "abc"], ["--variant", "x"]])
def test_cli_rejects_invalid_usage(argv, tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        am.main([*argv, "-o", str(tmp_path / "x.png")])
    assert excinfo.value.code == 2


def test_cli_fails_when_the_corpus_is_too_short(tmp_path, capsys):
    short = tmp_path / "short.txt"
    short.write_text("poucas palavras aqui")
    code, stdout, stderr = run_cli(["--text-file", str(short), "-o", str(tmp_path / "x.png")], capsys)

    assert code == 1 and stdout == "" and stderr


def test_cli_default_corpus_is_the_python_reference_manual(tmp_path, capsys):
    pytest.importorskip("pydoc_data.topics")
    out = tmp_path / "manual.png"
    code, _, stderr = run_cli(["-t", "16", "-o", str(out)], capsys)

    assert code == 0 and out.exists() and "manual de referencia do Python" in stderr


def test_cli_fails_when_the_corpus_file_is_missing(tmp_path, capsys):
    code, stdout, _ = run_cli(["--text-file", str(tmp_path / "nao_existe.txt"), "-o", str(tmp_path / "x.png")], capsys)

    assert code == 1 and stdout == ""


# --- arvore real: o tree.json do build_tree.py e uma janela de IDs ----------------------------

def zipf_tree(vocab=300, tokenizer="HuggingFaceTB/SmolLM3-3B-Base", source="epfml/FineWeb2-HQ:por_Latn"):
    """Um tree.json como o build_tree.py grava: contagens Zipf, Huffman puro, profundidade = maior codigo."""
    counts = zipf_counts(vocab)
    codes = token_partition.huffman_codes(counts)
    return {"vocab": vocab, "tokens": sum(counts), "depth": max(map(len, codes)), "counts": counts,
            "codes": codes, "tokenizer": tokenizer, "source": source, "documents": 12}


def window_ids(vocab, length, seed):
    """length + 1 IDs de uma sequencia Zipf (a mesma arvore de zipf_tree(vocab))."""
    _, tokens, targets = zipf_sequence(vocab, length, seed)
    return tokens + targets[-1:]


@pytest.mark.parametrize("text,expected", [
    ("[3, 1, 4]", [3, 1, 4]),
    ("3 1 4", [3, 1, 4]),
    ("3,1,4\n1, 5", [3, 1, 4, 1, 5]),
    ("  [7]\n", [7]),
])
def test_read_ids_accepts_json_lists_and_plain_separated_numbers(text, expected):
    assert am.read_ids(text) == expected


@pytest.mark.parametrize("text", ["", "   ", "[]", "1 a 3", "[1, 2.5]", "[1, true]", '["1"]', '{"a": 1}', "-3 4", "[-3, 4]",
                                  "[1, [2]]", "1.5"])
def test_read_ids_rejects_anything_that_is_not_a_list_of_ids(text):
    with pytest.raises(ValueError):
        am.read_ids(text)


def test_window_takes_length_plus_one_ids_from_start():
    assert am.window(list(range(100)), 10, 5) == list(range(5, 16))
    assert am.window(list(range(11)), 10, 0) == list(range(11))        # cabe exatamente


@pytest.mark.parametrize("total,length,start", [(10, 10, 0), (20, 10, 10), (5, 3, 2), (0, 2, 0)])
def test_window_rejects_a_stream_that_is_too_short(total, length, start):
    with pytest.raises(ValueError, match="tokens"):
        am.window(list(range(total)), length, start)


def test_window_rejects_a_negative_start():
    with pytest.raises(ValueError, match="tokens"):
        am.window(list(range(100)), 10, -1)


class RecordingTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, text, **kwargs):
        self.calls.append((text, kwargs))
        return {"input_ids": [5, 6, 7]}


def test_encode_text_tokenizes_the_whole_text_without_special_tokens():
    tokenizer = RecordingTokenizer()

    assert am.encode_text(tokenizer, "um dois tres") == [5, 6, 7]       # sem EOS no fim: e um trecho, nao um documento
    assert tokenizer.calls == [("um dois tres", {"add_special_tokens": False})]


@pytest.mark.parametrize("variant", am.VARIANTS)
def test_tree_case_builds_the_figure_case_from_the_tree_file(variant):
    tree = zipf_tree(300)
    ids = window_ids(300, 40, seed=5)
    case = am.tree_case(tree, ids, variant, window_start=7, window_source="amostra.txt")

    assert case.codes == tree["codes"] and case.tokens == ids[:-1] and case.targets == ids[1:]
    assert case.variant == variant and case.depth == tree["depth"]
    assert len(case.vocab) == 300 and case.corpus_tokens == tree["tokens"] and case.window_start == 7
    assert (case.unit, case.source, case.tokenizer, case.window_source) == (
        "tokens", "epfml/FineWeb2-HQ:por_Latn", "HuggingFaceTB/SmolLM3-3B-Base", "amostra.txt")
    expected = shared_prefix_oracle(tree["codes"], case.tokens, case.targets)
    if variant == "smol":
        for row in expected:
            row[0] = tree["depth"]                                          # a posicao 0 (sink) e lida por todas as camadas
    assert case.count.tolist() == expected


def test_tree_case_matches_the_depth_of_a_real_sized_tree_without_a_tokenizer():
    counts = zipf_counts(5000)
    codes = token_partition.huffman_codes(counts)
    tree = {"vocab": 5000, "tokens": sum(counts), "depth": max(map(len, codes)), "counts": counts, "codes": codes}
    ids = window_ids(5000, 30, seed=1)
    case = am.tree_case(tree, ids)

    assert case.depth == tree["depth"] >= 12 and case.source == "" and case.tokenizer == ""
    assert case.count.tolist() == shared_prefix_oracle(codes, case.tokens, case.targets)


@pytest.mark.parametrize("ids", [[1, 2, 50], [1, -1, 2], [50, 1], [0, 51]])
def test_tree_case_rejects_ids_outside_the_tree_vocabulary(ids):
    with pytest.raises(ValueError, match="vocabul"):
        am.tree_case(zipf_tree(50), ids)


def test_tree_case_accepts_the_last_id_of_the_vocabulary():
    case = am.tree_case(zipf_tree(50), [49, 0, 49])
    assert case.tokens == [49, 0] and case.targets == [0, 49]


@pytest.mark.parametrize("ids", [[], [3]])
def test_tree_case_needs_at_least_one_input_and_one_target(ids):
    with pytest.raises(ValueError):
        am.tree_case(zipf_tree(50), ids)


def test_tree_case_rejects_codes_that_are_not_a_huffman_tree():
    tree = zipf_tree(50)
    tree["codes"] = ["0", "0"] + tree["codes"][2:]
    with pytest.raises(ValueError):
        am.tree_case(tree, [1, 2, 3])


# --- o painel B com tokens: pixels e texto --------------------------------------------------

@pytest.fixture(scope="module")
def drawn_tokens(tmp_path_factory):
    scale = am.tree_case(zipf_tree(300), window_ids(300, 16, seed=11), window_start=3, window_source="amostra.txt")
    fig, axes = am.build_figure(am.genesis_case(), scale)
    path = tmp_path_factory.mktemp("fig_tokens") / "m.png"
    fig.savefig(path, dpi=fig.dpi)
    return scale, fig, axes, Image.open(path).convert("RGB")


def test_every_cell_of_the_token_panel_has_the_ramp_color_of_its_count(drawn_tokens):
    case, fig, axes, image = drawn_tokens
    colors = am.ramp_colors(case.depth)

    for t in range(16):
        for s in range(16):
            expected = am.FUTURE if s > t else colors[case.count[t, s].item() - 1]
            assert close(pixel_at(image, fig, axes["scale"], t, s), expected), (t, s)


def test_token_panel_names_tokens_tree_source_tokenizer_and_window(drawn_tokens):
    case, fig, _, _ = drawn_tokens
    texts = [text.get_text() for text in fig.texts]

    assert f"B · Escala realista: V = 300 tokens, D = {case.depth} camadas, T = 16" in texts
    assert any("epfml/FineWeb2-HQ:por_Latn" in text for text in texts)
    assert any("HuggingFaceTB/SmolLM3-3B-Base" in text for text in texts)
    assert "Sequência: trecho real de 17 tokens de amostra.txt." in texts
    assert not any("palavras" in text for text in texts)


def test_word_panel_keeps_its_wording(drawn):
    scale, fig = drawn[1], drawn[2]
    texts = [text.get_text() for text in fig.texts]

    assert f"B · Escala realista: V = {len(scale.vocab)} palavras, D = {scale.depth} camadas, T = 14" in texts
    assert "Sequência: trecho real de 15 palavras desse mesmo corpus." in texts


@pytest.mark.parametrize("share,text", [(0.0, "0,0%"), (0.004, "0,4%"), (0.0996, "10%"), (0.5, "50%"),
                                        (0.498, "50%"), (1.0, "100%")])
def test_percent_keeps_one_decimal_below_ten_percent(share, text):
    assert am._pt_percent(share) == text


def test_stats_line_does_not_round_a_small_share_down_to_zero():
    scale = am.tree_case(zipf_tree(5000), window_ids(5000, 40, seed=1))
    stats = am.summary(scale)
    fig, _ = am.build_figure(am.genesis_case(), scale)
    texts = [text.get_text() for text in fig.texts]

    full = am._pt_percent(stats["full_share"])
    assert 0 < stats["full_share"] < 0.1 and "," in full                  # o caso em que "0%" enganava
    assert (f"{am._pt_percent(stats['single_share'])} das células só a camada raiz lê; "
            f"{full} são lidas pelas {scale.depth} camadas.") in texts


def test_font_choice_skips_families_that_are_not_installed():
    assert am._available(["Inter", "DejaVu Sans"], installed={"DejaVu Sans"}) == ["DejaVu Sans"]
    assert am._available(["Inter SemiBold", "Inter", "DejaVu Sans"], installed={"Inter", "DejaVu Sans"}) == [
        "Inter", "DejaVu Sans"]
    assert am._available(["Inter"], installed=set()) == ["DejaVu Sans"]       # sempre sobra a fonte que vem com o matplotlib


def test_without_the_inter_font_the_figure_is_drawn_without_font_warnings(tmp_path):
    """Na maquina de quem nao tem a Inter, o stderr nao pode virar centenas de 'findfont: ... not found'."""
    import subprocess
    from pathlib import Path

    script = (
        "import matplotlib.font_manager as fm\n"
        "fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist if 'Inter' not in f.name]\n"
        "import attention_matrix as am\n"
        "assert am.FONT == ['DejaVu Sans'], am.FONT\n"
        "fig, _ = am.build_figure(am.genesis_case(), am.genesis_case())\n"
        "fig.savefig(r'%s', dpi=fig.dpi)\n" % (tmp_path / "x.png")
    )
    result = subprocess.run([sys.executable, "-c", script], cwd=Path(am.__file__).parent, capture_output=True, text=True)

    assert result.returncode == 0, result.stderr[-400:]
    assert "findfont" not in result.stderr and (tmp_path / "x.png").exists()


def renderer_of(fig):
    """Uma Figure sem pyplot so tem o canvas base; o Agg mede o texto como o savefig o desenha."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    return FigureCanvasAgg(fig).get_renderer()


def test_every_text_of_the_token_figure_fits_inside_the_canvas(drawn_tokens):
    fig = drawn_tokens[1]
    renderer = renderer_of(fig)
    width = fig.get_figwidth() * fig.dpi

    for text in fig.texts:
        box = text.get_window_extent(renderer)
        assert box.x0 >= 0 and box.x1 <= width - am.MARGIN / 2, text.get_text()


def test_long_names_are_shortened_to_fit_the_header():
    long_name = "FineWeb2-HQ_por_Latn_amostra_sem_urls_limpa_2024-11-02_versao_final_revisada.txt"
    short = am._shorten(long_name)

    assert len(short) <= 32 and "…" in short and short.startswith("FineWeb2") and short.endswith(".txt")
    assert am._shorten("amostra.txt") == "amostra.txt"

    scale = am.tree_case(zipf_tree(300, tokenizer="org/" + long_name, source="dataset/" + long_name),
                         window_ids(300, 16, seed=2), window_source=long_name)
    fig, _ = am.build_figure(am.genesis_case(), scale)
    renderer = renderer_of(fig)
    assert all(text.get_window_extent(renderer).x1 <= fig.get_figwidth() * fig.dpi - am.MARGIN / 2
               for text in fig.texts)


# --- CLI com --tree ---------------------------------------------------------------------------

@pytest.fixture
def tree_file(tmp_path):
    path = tmp_path / "tree.json"
    path.write_text(json.dumps(zipf_tree(300)))
    return path


@pytest.fixture
def ids_file(tmp_path):
    path = tmp_path / "ids.json"
    path.write_text(json.dumps(window_ids(300, 40, seed=9)))
    return path


@pytest.fixture
def captured_scale(monkeypatch):
    seen = {}
    build = am.build_figure

    def spy(genesis, scale):
        seen["scale"] = scale
        return build(genesis, scale)

    monkeypatch.setattr(am, "build_figure", spy)
    return seen


def test_cli_draws_the_token_panel_from_a_tree_file_and_ids(tree_file, ids_file, tmp_path, capsys):
    out = tmp_path / "real.png"
    code, stdout, stderr = run_cli(["--tree", str(tree_file), "--ids", str(ids_file), "-t", "20", "-o", str(out)], capsys)

    depth = zipf_tree(300)["depth"]
    assert code == 0 and out.exists() and Image.open(out).size[0] == 1800
    assert stdout.splitlines() == [str(out.resolve())]
    assert f"V=300, D={depth}, T=20" in stderr and "painel A" in stderr
    assert "arvore tree.json" in stderr and "tokenizador=HuggingFaceTB/SmolLM3-3B-Base" in stderr
    assert "fonte=epfml/FineWeb2-HQ:por_Latn" in stderr and "janela a partir do token 0" in stderr


def test_cli_takes_t_inputs_from_start_with_the_next_ids_as_targets(tree_file, tmp_path, capsys, captured_scale):
    ids = window_ids(300, 40, seed=9)
    path = tmp_path / "ids.txt"
    path.write_text(" ".join(map(str, ids)))                                  # formato simples: IDs separados por espaco
    code, _, stderr = run_cli(["--tree", str(tree_file), "--ids", str(path), "-t", "20", "--start", "5",
                               "-o", str(tmp_path / "x.png")], capsys)

    case = captured_scale["scale"]
    assert code == 0 and case.tokens == ids[5:25] and case.targets == ids[6:26] and case.window_start == 5
    assert case.window_source == "ids.txt" and "janela a partir do token 5" in stderr


def test_cli_token_panel_follows_the_smol_variant(tree_file, ids_file, tmp_path, capsys, captured_scale):
    code, _, stderr = run_cli(["--tree", str(tree_file), "--ids", str(ids_file), "-t", "20", "--variant", "smol",
                               "-o", str(tmp_path / "x.png")], capsys)

    case = captured_scale["scale"]
    assert code == 0 and case.variant == "smol" and "sink" in stderr
    assert (case.count[:, 0] == case.depth).all()


@pytest.mark.parametrize("argv", [
    ["--ids", "ids.json"],
    ["--tokenizer", "x"],
    ["--start", "3"],
    ["--start", "0"],
    ["--tree", "tree.json"],
    ["--tree", "tree.json", "--ids", "ids.json", "--text-file", "t.txt"],
    ["--tree", "tree.json", "--ids", "ids.json", "--tokenizer", "x"],
    ["--tree", "tree.json", "--ids", "ids.json", "--start", "-1"],
    ["--tree", "tree.json", "--ids", "ids.json", "--start", "abc"],
])
def test_cli_rejects_invalid_token_options(argv, tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        am.main([*argv, "-o", str(tmp_path / "x.png")])
    assert excinfo.value.code == 2


def test_cli_fails_on_ids_outside_the_tree_vocabulary(tree_file, tmp_path, capsys):
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(list(range(299)) + [300, 5]))
    code, stdout, stderr = run_cli(["--tree", str(tree_file), "--ids", str(ids), "-t", "4", "--start", "296",
                                    "-o", str(tmp_path / "x.png")], capsys)

    assert code == 1 and stdout == "" and "vocabul" in stderr and "300" in stderr


def test_cli_fails_when_the_ids_do_not_fill_the_window(tree_file, ids_file, tmp_path, capsys):
    code, stdout, stderr = run_cli(["--tree", str(tree_file), "--ids", str(ids_file), "-t", "64",
                                    "-o", str(tmp_path / "x.png")], capsys)

    assert code == 1 and stdout == "" and "tokens" in stderr and "65" in stderr


def test_cli_fails_on_a_malformed_ids_file(tree_file, tmp_path, capsys):
    ids = tmp_path / "ids.txt"
    ids.write_text("1 dois 3")
    code, stdout, _ = run_cli(["--tree", str(tree_file), "--ids", str(ids), "-t", "2", "-o", str(tmp_path / "x.png")], capsys)

    assert code == 1 and stdout == ""


@pytest.mark.parametrize("content", [None, "{", json.dumps({"vocab": 3}),
                                     json.dumps({"vocab": 3, "depth": 2, "counts": [1, 2], "codes": ["0", "10", "11"]})])
def test_cli_fails_on_a_missing_or_inconsistent_tree_file(content, ids_file, tmp_path, capsys):
    tree = tmp_path / "bad.json"
    if content is not None:
        tree.write_text(content)
    code, stdout, _ = run_cli(["--tree", str(tree), "--ids", str(ids_file), "-t", "4", "-o", str(tmp_path / "x.png")], capsys)

    assert code == 1 and stdout == ""


def test_cli_explains_how_to_proceed_without_the_transformers_package(tree_file, tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)               # import transformers -> ImportError
    text = tmp_path / "texto.txt"
    text.write_text("um texto qualquer")
    code, stdout, stderr = run_cli(["--tree", str(tree_file), "--text-file", str(text), "-o", str(tmp_path / "x.png")], capsys)

    assert code == 1 and stdout == "" and "transformers" in stderr and "--ids" in stderr
