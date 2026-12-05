"""Tests for the adaptive_dataset CLI, with the dataset stubbed out."""
import json

import pytest

import adaptive_dataset

SAMPLE_TEXTS = [
    "Primeiro documento com texto em portugues.",
    "Segundo documento, um pouco mais longo, com repeticoes.",
    "Primeiro documento com texto em portugues.",
]


@pytest.fixture
def stub_dataset(monkeypatch):
    monkeypatch.setattr(
        adaptive_dataset,
        "load_texts",
        lambda config, max_docs, max_chars: (SAMPLE_TEXTS[:max_docs], 123),
    )


def run_cli(argv, capsys):
    code = adaptive_dataset.main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_cli_writes_artifacts(stub_dataset, tmp_path, capsys):
    prefix = tmp_path / "arvore"
    code, out, err = run_cli(["-o", str(prefix)], capsys)

    assert code == 0
    for algorithm in ("fgk", "vitter"):
        dot = tmp_path / f"arvore.{algorithm}.dot"
        json_path = tmp_path / f"arvore.{algorithm}.json"
        tsv = tmp_path / f"arvore.{algorithm}.tsv"
        assert dot.exists()
        assert json_path.exists()
        assert tsv.exists()
        assert str(dot.resolve()) in out

    payload = json.loads((tmp_path / "arvore.vitter.json").read_text())
    assert payload["algorithm"] == "vitter"
    assert payload["bytes"] == len("".join(SAMPLE_TEXTS).encode("utf-8"))
    assert payload["leaves"]

    assert "fgk" in err and "vitter" in err and "static" in err


def test_cli_single_algorithm(stub_dataset, tmp_path, capsys):
    prefix = tmp_path / "so_vitter"
    code, out, err = run_cli(["-a", "vitter", "-o", str(prefix)], capsys)

    assert code == 0
    assert (tmp_path / "so_vitter.vitter.dot").exists()
    assert not (tmp_path / "so_vitter.fgk.dot").exists()


def test_cli_rejects_unknown_config(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        adaptive_dataset.main(["-c", "xx_YY", "-o", str(tmp_path / "x")])
    assert excinfo.value.code == 2


def test_cli_rejects_negative_limits(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        adaptive_dataset.main(["--max-docs", "-1", "-o", str(tmp_path / "x")])
    assert excinfo.value.code == 2


def test_static_huffman_is_prefix_free():
    data = b"aaaaabbbccd"
    total, codes = adaptive_dataset.static_huffman_bits(data)
    assert total == sum(len(codes[byte]) for byte in data)
    ordered = sorted(codes.values())
    for index, shorter in enumerate(ordered):
        for longer in ordered[index + 1:]:
            assert not longer.startswith(shorter)
