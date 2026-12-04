"""Tests for token_partition: balanced token groups, Huffman prefixes and the CLI."""
import json

import pytest

import token_partition

SAMPLE_TEXTS = [
    "Primeiro documento com texto em portugues, bastante repetido.",
    "Segundo documento, um pouco mais longo, com repeticoes e acentos.",
    "Primeiro documento com texto em portugues, bastante repetido.",
]


def zipf_counts(vocab: int, exponent: float = 1.0, scale: int = 10_000_000) -> list[int]:
    weights = [rank ** -exponent for rank in range(1, vocab + 1)]
    total = sum(weights)
    return [max(1, round(scale * weight / total)) for weight in weights]


class FakeTokenizer:
    """Tokenizer de brinquedo: um token por caractere, ID = codepoint % vocab."""

    def __init__(self, vocab_size: int = 300):
        self.vocab_size = vocab_size

    def __len__(self):
        return self.vocab_size

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [[ord(ch) % self.vocab_size for ch in text] for text in texts]}

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def stub_inputs(monkeypatch, texts=None):
    texts = SAMPLE_TEXTS if texts is None else texts
    monkeypatch.setattr(token_partition, "load_tokenizer", lambda model: FakeTokenizer())
    monkeypatch.setattr(
        token_partition,
        "iter_texts",
        lambda config, max_docs, max_chars: iter(texts[:max_docs] if max_docs else texts),
    )


@pytest.fixture
def stub_tokenizer_and_dataset(monkeypatch):
    stub_inputs(monkeypatch)


def run_cli(argv, capsys):
    code = token_partition.main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# --- balanced_groups -------------------------------------------------------

def test_balanced_groups_cover_every_id_and_nest_by_prefix():
    counts = zipf_counts(500)
    group_of = token_partition.balanced_groups(counts, 3)

    assert len(group_of) == len(counts)
    assert set(group_of) == set(range(8))
    # o grupo de profundidade 1 e o bit mais significativo do de profundidade 3
    assert [group >> 2 for group in group_of] == token_partition.balanced_groups(counts, 1)
    assert [group >> 1 for group in group_of] == token_partition.balanced_groups(counts, 2)


def test_balanced_groups_equalize_mass_on_zipf():
    counts = zipf_counts(2000)
    group_of = token_partition.balanced_groups(counts, 3)
    masses = token_partition.group_masses(counts, group_of, 8)

    assert sum(masses) == pytest.approx(1.0)
    assert max(masses) - min(masses) < 0.002


def test_balanced_groups_are_deterministic():
    counts = zipf_counts(300)
    assert token_partition.balanced_groups(counts, 3) == token_partition.balanced_groups(counts, 3)


def test_zero_count_tokens_split_vocabulary_evenly():
    counts = [5, 3] + [0] * 6
    group_of = token_partition.balanced_groups(counts, 1)

    assert group_of.count(0) == 4
    assert group_of.count(1) == 4


def test_heavy_token_stays_alone():
    counts = [90, 5, 5]
    group_of = token_partition.balanced_groups(counts, 1)
    masses = token_partition.group_masses(counts, group_of, 2)

    assert sorted(masses) == pytest.approx([0.1, 0.9])
    assert group_of[1] == group_of[2] != group_of[0]


# --- huffman_prefix_masses -------------------------------------------------

def test_huffman_prefix_masses_match_the_equal_frequency_example():
    # Genesis 1:1 tokenizado em 11 tokens de frequencia 1 (a arvore do PNG):
    # no nivel 3 ha cinco nos de massa 1 e tres de massa 2.
    masses = token_partition.huffman_prefix_masses([1] * 11, 3)

    assert masses == pytest.approx([1 / 11] * 5 + [2 / 11] * 3)


def test_huffman_prefix_masses_sum_to_one_and_respect_depth():
    counts = zipf_counts(300)
    for depth in (1, 2, 3):
        masses = token_partition.huffman_prefix_masses(counts, depth)
        assert sum(masses) == pytest.approx(1.0)
        assert len(masses) <= 2 ** depth


def test_huffman_prefix_masses_keep_unseen_tokens_as_zero_mass_nodes():
    # a arvore cobre o vocabulario inteiro: IDs sem ocorrencia sao folhas de massa 0
    assert token_partition.huffman_prefix_masses([0, 5, 0], 3) == pytest.approx([0.0, 0.0, 1.0])


# --- huffman_codes / huffman_levels ----------------------------------------

# Genesis 1:1 tokenizado em 11 tokens, na ordem de primeira ocorrencia: o PNG.
PNG_CODES = ["1010", "1011", "1100", "1101", "1110", "1111", "000", "001", "010", "011", "100"]


def test_huffman_codes_reproduce_the_png_tree():
    assert token_partition.huffman_codes([1] * 11) == PNG_CODES


def test_huffman_codes_are_complete_prefix_free_and_kraft_tight():
    counts = zipf_counts(300) + [0] * 50  # IDs sem ocorrencia tambem recebem codigo
    codes = token_partition.huffman_codes(counts)

    assert len(codes) == 350 and all(codes)
    assert sum(2 ** -len(code) for code in codes) == pytest.approx(1.0)
    ordered = sorted(codes)
    for shorter, longer in zip(ordered, ordered[1:]):
        assert not longer.startswith(shorter)


def test_huffman_codes_give_frequent_tokens_shorter_codes():
    codes = token_partition.huffman_codes(zipf_counts(200))
    assert len(codes[0]) < len(codes[199])


def test_huffman_codes_single_token_vocabulary():
    assert token_partition.huffman_codes([5]) == ["0"]


def test_huffman_levels_match_the_png_tree():
    rows = token_partition.huffman_levels([1] * 11, PNG_CODES)

    assert [row["depth"] for row in rows] == [0, 1, 2, 3, 4]
    assert [row["nodes"] for row in rows] == [1, 2, 4, 8, 11]
    assert [row["leaves"] for row in rows] == [0, 0, 0, 5, 11]
    assert [row["internal"] for row in rows] == [1, 2, 4, 3, 0]
    assert [row["leaf_mass"] for row in rows] == pytest.approx([0, 0, 0, 5 / 11, 1.0])
    assert rows[0]["collision"] == pytest.approx(1.0)
    assert rows[1]["collision"] == pytest.approx((4 / 11) ** 2 + (7 / 11) ** 2)


def test_huffman_tree_root_holds_every_token_and_leaves_hold_exactly_one():
    counts = zipf_counts(300) + [0] * 50
    codes = token_partition.huffman_codes(counts)
    rows = token_partition.huffman_levels(counts, codes)

    assert len(set(codes)) == 350                      # um codigo (uma folha) por token
    assert rows[0]["nodes"] == 1                       # a raiz e um unico no ...
    assert rows[0]["collision"] == pytest.approx(1.0)  # ... com toda a massa
    assert (rows[-1]["nodes"], rows[-1]["leaves"], rows[-1]["internal"]) == (350, 350, 0)
    assert rows[-1]["leaf_mass"] == pytest.approx(1.0)
    assert sum(row["internal"] for row in rows) == 349  # V - 1 nos internos


# --- spearman_id_vs_frequency ----------------------------------------------

def test_spearman_detects_id_order():
    assert token_partition.spearman_id_vs_frequency([9, 7, 5, 3, 1]) == pytest.approx(1.0)
    assert token_partition.spearman_id_vs_frequency([1, 3, 5, 7, 9]) == pytest.approx(-1.0)


def test_spearman_of_constant_counts_is_zero():
    assert token_partition.spearman_id_vs_frequency([4, 4, 4, 4]) == 0.0


# --- random_balance --------------------------------------------------------

def test_random_balance_is_reproducible_and_normalized():
    counts = zipf_counts(400)
    first = token_partition.random_balance(counts, 3, seed=7, trials=5)
    again = token_partition.random_balance(counts, 3, seed=7, trials=5)

    assert first == again
    assert set(first) == {1, 2, 3}
    for low, high in first.values():
        assert 0.0 <= low <= high <= 1.0


# --- CLI ---------------------------------------------------------------------

def test_cli_writes_artifacts(stub_tokenizer_and_dataset, tmp_path, capsys):
    prefix = tmp_path / "particao"
    code, out, err = run_cli(["-d", "2", "-o", str(prefix)], capsys)

    assert code == 0
    json_path = tmp_path / "particao.partition.json"
    tsv_path = tmp_path / "particao.partition.tsv"
    assert json_path.exists() and tsv_path.exists()
    assert str(json_path.resolve()) in out and str(tsv_path.resolve()) in out

    payload = json.loads(json_path.read_text())
    assert payload["groups"] == 4
    assert payload["vocab_size"] == 300
    assert len(payload["group_of_id"]) == 300
    assert set(payload["group_of_id"]) <= set(range(4))

    rows = tsv_path.read_text().splitlines()
    assert rows[0] == "id\tcount\tgroup\tcode\thuffman_code"
    assert len(rows) == 301
    assert all(len(row.split("\t")) == 5 for row in rows)

    assert len(payload["huffman_code_of_id"]) == 300 and all(payload["huffman_code_of_id"])
    assert payload["huffman_levels"][0]["depth"] == 0
    assert payload["huffman_levels"][0]["nodes"] == 1
    assert payload["huffman_levels"][-1]["leaves"] == 300

    for expected in ("Spearman", "bisseccao", "huffman", "sorteio", "niveis da arvore de Huffman",
                     "raiz: 300 tokens", "vetores de roteador: 299"):
        assert expected in err


def test_cli_stdout_has_only_paths(stub_tokenizer_and_dataset, tmp_path, capsys):
    _, out, _ = run_cli(["-d", "2", "-o", str(tmp_path / "x")], capsys)

    assert all(line.startswith("/") for line in out.splitlines())


def test_cli_warns_when_one_token_exceeds_group_share(monkeypatch, tmp_path, capsys):
    stub_inputs(monkeypatch, ["a" * 200 + "bcdefghij" * 3])
    code, _, err = run_cli(["-d", "3", "-o", str(tmp_path / "x")], capsys)

    assert code == 0
    assert "excede" in err


def test_cli_help_does_not_load_the_tokenizer(monkeypatch, capsys):
    def boom(model):
        raise AssertionError("tokenizer carregado")

    monkeypatch.setattr(token_partition, "load_tokenizer", boom)
    with pytest.raises(SystemExit) as excinfo:
        token_partition.main(["--help"])
    assert excinfo.value.code == 0


def test_cli_rejects_unknown_config(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        token_partition.main(["-c", "xx_YY", "-o", str(tmp_path / "x")])
    assert excinfo.value.code == 2


@pytest.mark.parametrize("depth", ["0", "-1", "99"])
def test_cli_rejects_invalid_depth(depth, tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        token_partition.main(["-d", depth, "-o", str(tmp_path / "x")])
    assert excinfo.value.code == 2


def test_cli_rejects_negative_limits(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        token_partition.main(["--max-docs", "-1", "-o", str(tmp_path / "x")])
    assert excinfo.value.code == 2


def test_cli_fails_when_no_tokens_are_counted(monkeypatch, tmp_path):
    stub_inputs(monkeypatch, [])
    with pytest.raises(SystemExit) as excinfo:
        token_partition.main(["-o", str(tmp_path / "x")])
    assert excinfo.value.code == 1


def test_cli_fails_when_distinct_tokens_are_fewer_than_groups(monkeypatch, tmp_path):
    stub_inputs(monkeypatch, ["abab"])
    with pytest.raises(SystemExit) as excinfo:
        token_partition.main(["-d", "3", "-o", str(tmp_path / "x")])
    assert excinfo.value.code == 1
