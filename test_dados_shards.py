"""Tests for dados_shards: training windows without replacement, and validation windows, read from raw uint32 shards."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

import dados_shards as ds  # noqa: E402
import finetune_smol_tree as ft  # noqa: E402


def write_shard(path, values):
    np.asarray(values, dtype=np.uint32).tofile(path)
    return path


@pytest.fixture
def shards(tmp_path):
    # every token is unique, so a target names its position: shard a holds 0..102, shard b 1000..1076
    return [write_shard(tmp_path / "a.u32", np.arange(103)), write_shard(tmp_path / "b.u32", np.arange(1000, 1077))]


def epoch_windows(source, epoch=0):
    return [source.janela(epoch * source.por_epoca + p).tolist() for p in range(source.por_epoca)]


def test_one_epoch_uses_every_window_once_and_targets_every_token_once(shards):
    source = ds.JanelasSemReposicao(shards, seq_len=10)

    assert source.por_epoca == 10 + 7 and source.tokens == 103 + 77       # (n - 1) // seq_len windows per shard
    windows = epoch_windows(source)
    assert all(len(window) == 11 for window in windows)
    targets = sorted(token for window in windows for token in window[1:])
    assert targets == list(range(1, 101)) + list(range(1001, 1071))     # no repeat, no gap; the tail that fills no window stays out
    assert sorted(window[0] for window in windows) == list(range(0, 100, 10)) + list(range(1000, 1070, 10))


def test_the_order_is_a_seeded_shuffle_that_changes_every_epoch(shards):
    source = ds.JanelasSemReposicao(shards, seq_len=10, semente=3)
    first, second = epoch_windows(source), epoch_windows(source, epoch=1)

    assert sorted(first) == sorted(second) and first != second           # the same windows, in a new order
    assert first != sorted(first)                                        # shuffled, not in file order
    assert epoch_windows(ds.JanelasSemReposicao(shards, seq_len=10, semente=3)) == first
    assert epoch_windows(ds.JanelasSemReposicao(shards, seq_len=10, semente=4)) != first


def test_a_batch_depends_only_on_its_position_in_the_stream(shards):
    walked = ds.JanelasSemReposicao(shards, seq_len=10)
    stream = [walked.lote(position, 3, "cpu") for position in range(0, 30, 3)]

    tokens, targets = ds.JanelasSemReposicao(shards, seq_len=10).lote(15, 3, "cpu")     # a restart at position 15
    assert torch.equal(tokens, stream[5][0]) and torch.equal(targets, stream[5][1])     # windows 15, 16 and, past the epoch, 17
    assert tokens.dtype == targets.dtype == torch.int64 and tokens.shape == (3, 10)
    assert torch.equal(tokens[:, 1:], targets[:, :-1])                                  # the targets are the inputs shifted by one


def test_validation_windows_are_eval_windows_spread_over_the_shard(tmp_path):
    values = np.random.default_rng(0).integers(0, 50_000, size=2_000)
    path = write_shard(tmp_path / "val.u32", values)

    got = ds.janelas_de_validacao(path, 16, 4, "cpu")
    expected = ft.eval_windows(torch.tensor(values, dtype=torch.long), 16, 4, "cpu", spread=True)
    assert len(got) == len(expected) == 16                               # 64 windows, 4 per batch
    for (tokens, targets), (want_tokens, want_targets) in zip(got, expected, strict=True):
        assert torch.equal(tokens, want_tokens) and torch.equal(targets, want_targets)


def test_rejects_files_that_are_not_uint32_or_hold_no_window(tmp_path):
    (tmp_path / "odd.u32").write_bytes(b"\x00" * 6)
    with pytest.raises(ValueError, match="multiplo de 4"):
        ds.JanelasSemReposicao([tmp_path / "odd.u32"], seq_len=4)

    short, empty = write_shard(tmp_path / "short.u32", np.arange(4)), write_shard(tmp_path / "empty.u32", [])
    with pytest.raises(ValueError, match="janela inteira"):
        ds.JanelasSemReposicao([short, empty], seq_len=4)
    with pytest.raises(ValueError, match="menor que uma janela"):
        ds.janelas_de_validacao(short, 4, 2, "cpu")
    assert ds.JanelasSemReposicao([empty, write_shard(tmp_path / "ok.u32", np.arange(9))], seq_len=4).por_epoca == 2
