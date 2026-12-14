"""Tests for tokenizar_shards.py: raw uint32 shards that match the training stream and count_shards reads."""
import json

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
transformers = pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

import count_shards  # noqa: E402
import finetune_smol_tree as ft  # noqa: E402
import tokenizar_shards as ts  # noqa: E402
from test_finetune_smol_tree import tiny_setup  # noqa: E402,F401  (tokenizer minusculo)


@pytest.fixture(scope="module")
def tok(tiny_setup):
    model_dir, _ = tiny_setup
    return transformers.AutoTokenizer.from_pretrained(model_dir)


@pytest.fixture(scope="module")
def texts(tiny_setup):
    _, corpus = tiny_setup
    return [doc for doc in corpus.read_text().split("\n\n") if doc][:40]


def write_parquet(path, texts, row_group_size=7):
    """Like the FineWeb2-HQ shards: a `text` column next to a heavier `embeddings` one."""
    table = pa.table({"text": texts, "embeddings": [[0.5] * 16 for _ in texts]})
    pq.write_table(table, path, row_group_size=row_group_size)


def test_tokenized_stream_is_the_training_stream_with_document_starts(tok, texts):
    ids, starts = ts.tokenizar(tok, texts)

    assert ids.dtype == np.uint32 and starts.dtype == np.int64
    assert ids.tolist() == ft.tokenize(tok, texts)
    lengths = [len(doc) + 1 for doc in tok(texts, add_special_tokens=False)["input_ids"]]   # + EOS
    assert starts.tolist() == np.cumsum([0] + lengths[:-1]).tolist()


def test_empty_texts_are_skipped_like_the_streaming_loader(tok, texts):
    ids, starts = ts.tokenizar(tok, ["", texts[0], "", texts[1]])
    expected, _ = ts.tokenizar(tok, texts[:2])

    assert ids.tolist() == expected.tolist() and len(starts) == 2


def test_a_parquet_becomes_raw_ids_that_count_shards_counts(tok, texts, tmp_path):
    parquet = tmp_path / "000_00000.parquet"
    write_parquet(parquet, texts)
    base = tmp_path / "saida" / "000_00000"

    record = ts.processar_parquet(parquet, tok, base)

    ids = np.fromfile(f"{base}.u32", dtype=np.uint32)                    # cru, sem cabecalho
    expected, starts = ts.tokenizar(tok, texts)
    assert ids.tolist() == expected.tolist()
    assert np.load(f"{base}.docs.npy").tolist() == starts.tolist()
    assert record["docs"] == len(texts) and record["tokens"] == len(ids)
    vocab = len(tok)
    counted = count_shards.count_source(f"{base}.u32", np.dtype(np.uint32), vocab)
    assert counted.tolist() == np.bincount(ids, minlength=vocab).tolist()
    assert not list((tmp_path / "saida").glob("*.tmp"))                  # gravacao atomica, sem restos


def test_main_tokenizes_local_parquets_and_skips_the_finished_ones(tiny_setup, tok, texts, tmp_path, capsys):
    model_dir, _ = tiny_setup
    origem, saida = tmp_path / "parquet", tmp_path / "saida"
    origem.mkdir()
    write_parquet(origem / "000_00000.parquet", texts[:20])
    write_parquet(origem / "000_00001.parquet", texts[20:])
    args = ["-o", str(saida), "-t", str(model_dir), "--parquet-dir", str(origem), "-j", "2"]

    assert ts.main(args) == 0
    first = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert sorted(r["shard"] for r in first) == ["000_00000", "000_00001"]
    both = np.concatenate([np.fromfile(saida / f"000_0000{i}.u32", dtype=np.uint32) for i in range(2)])
    assert both.tolist() == ft.tokenize(tok, texts)

    assert ts.main(args) == 0                                           # retomada: nada a refazer
    assert capsys.readouterr().out == ""
    assert ts.pendentes(["000_00000", "000_00001", "000_00002"], saida) == ["000_00002"]
