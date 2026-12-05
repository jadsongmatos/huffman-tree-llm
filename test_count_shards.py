"""Tests for count_shards: ID frequencies from raw pre-tokenized shards -> the same tree JSON as build_tree."""
import http.server
import json
import random
import subprocess
import sys
import threading
import types
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

import count_shards as cs

ROOT = Path(__file__).resolve().parent
VOCAB = 50


def write_shard(path, ids, dtype=np.uint32):
    """A raw, headerless shard: the layout of the OLMo-core data files."""
    np.asarray(ids, dtype=dtype).tofile(path)
    return str(path)


def oracle(streams, vocab=VOCAB):
    """Independent count: a plain Python Counter, no numpy."""
    counter = Counter()
    for stream in streams:
        counter.update(stream)
    return [counter.get(token, 0) for token in range(vocab)]


def run(*argv):
    return cs.main([str(item) for item in argv])


@pytest.fixture
def shards(tmp_path):
    """Four uint32 shards of different sizes over V = 50; IDs 40..49 never occur."""
    rng = random.Random(7)
    weights = [1.0 / (i + 1) for i in range(40)]
    streams = [rng.choices(range(40), weights=weights, k=n) for n in (23, 100, 1, 57)]
    paths = [write_shard(tmp_path / f"{i:06d}.npy", ids) for i, ids in enumerate(streams)]
    return paths, streams


@pytest.fixture
def build_tree_module():
    return pytest.importorskip("build_tree")


@pytest.fixture
def server(monkeypatch):
    """A local HTTP server that can truncate a transfer or answer with a status for the first requests."""
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    state = types.SimpleNamespace(files={}, hits=Counter(), drop=Counter(), status=defaultdict(list), url="",
                                  barrier=None)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            state.hits[self.path] += 1
            if state.barrier is not None:
                state.barrier.wait()                         # answers only when another request is in flight too
            if state.status[self.path]:
                self.send_error(state.status[self.path].pop(0))
                return
            body = state.files.get(self.path)
            if body is None:
                self.send_error(404)
                return
            cut = len(body)
            if state.drop[self.path] > 0:
                state.drop[self.path] -= 1
                cut = len(body) // 2
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[:cut])

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    state.url = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield state
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)


# ---------------------------------------------------------------- counting one shard

@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64])
@pytest.mark.parametrize("chunk", [1, 7, 4096])
def test_counts_match_an_independent_count(tmp_path, dtype, chunk):
    rng = random.Random(1)
    ids = [rng.randrange(VOCAB) for _ in range(103)]
    path = write_shard(tmp_path / "a.npy", ids, dtype)

    counts = cs.count_source(path, dtype, VOCAB, chunk_items=chunk)

    assert counts.tolist() == oracle([ids])
    assert counts.dtype == np.int64


def test_vocabulary_larger_than_the_ids_seen_is_padded_with_zeros(tmp_path):
    path = write_shard(tmp_path / "a.npy", [0, 3, 3], np.uint16)

    assert cs.count_source(path, np.uint16, 10).tolist() == [1, 0, 0, 2, 0, 0, 0, 0, 0, 0]


def test_an_empty_shard_counts_nothing(tmp_path):
    path = write_shard(tmp_path / "e.npy", [], np.uint32)

    counts = cs.count_source(path, np.uint32, VOCAB)

    assert len(counts) == VOCAB and not counts.any()


def test_a_size_that_is_not_a_multiple_of_the_dtype_is_rejected(tmp_path):
    path = tmp_path / "a.npy"
    path.write_bytes(np.arange(5, dtype=np.uint32).tobytes() + b"\x01\x02\x03")

    with pytest.raises(ValueError, match=r"a\.npy.*multiplo de 4"):
        cs.count_source(str(path), np.uint32, VOCAB, chunk_items=2)


@pytest.mark.parametrize("chunk", [1, 3, 4096])
@pytest.mark.parametrize("dtype", [np.uint16, np.uint32, np.uint64])
def test_an_id_outside_the_vocabulary_is_reported_with_its_absolute_position(tmp_path, chunk, dtype):
    path = write_shard(tmp_path / "a.npy", [1, 2, 3, 4, 5, VOCAB, 7], dtype)

    with pytest.raises(ValueError, match=rf"a\.npy.*ID {VOCAB} fora do vocabulario.*posicao 5"):
        cs.count_source(path, dtype, VOCAB, chunk_items=chunk)


def test_the_last_valid_id_is_accepted_and_the_first_invalid_is_not(tmp_path):
    ok = write_shard(tmp_path / "ok.npy", [VOCAB - 1], np.uint32)
    assert cs.count_source(ok, np.uint32, VOCAB)[VOCAB - 1] == 1

    bad = write_shard(tmp_path / "bad.npy", [VOCAB], np.uint32)
    with pytest.raises(ValueError, match="fora do vocabulario"):
        cs.count_source(bad, np.uint32, VOCAB)


def test_ids_beyond_the_signed_range_are_out_of_vocabulary_not_a_crash(tmp_path):
    path = write_shard(tmp_path / "a.npy", [1, 2**63 + 5], np.uint64)

    with pytest.raises(ValueError, match="fora do vocabulario.*posicao 1"):
        cs.count_source(path, np.uint64, VOCAB)


def test_a_real_npy_with_a_header_is_rejected(tmp_path):
    path = tmp_path / "a.npy"
    np.save(path, np.arange(10, dtype=np.uint32))

    with pytest.raises(ValueError, match="cabecalho"):
        cs.count_source(str(path), np.uint32, VOCAB)


def test_headerless_data_that_merely_starts_with_the_numpy_magic_is_accepted(tmp_path):
    ids = [0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59, 7, 0, 9]    # b"\x93NUMPY" + a version byte that is not 1-3; >= 8 bytes
    path = write_shard(tmp_path / "a.npy", ids, np.uint8)

    assert cs.count_source(path, np.uint8, 256).tolist() == oracle([ids], 256)


class Trickle:
    """A stream that returns at most `step` bytes per readinto, like a socket."""

    def __init__(self, data, step):
        self.data, self.step, self.at = data, step, 0

    def readinto(self, view):
        size = min(len(view), self.step, len(self.data) - self.at)
        view[:size] = self.data[self.at:self.at + size]
        self.at += size
        return size


def test_short_reads_from_a_stream_do_not_end_the_shard_early():
    ids = list(range(40))
    stream = Trickle(np.asarray(ids, dtype=np.uint32).tobytes(), step=5)      # 5 bytes: splits the items

    counts, received = cs._count_stream(stream, "trickle", np.dtype(np.uint32), VOCAB, chunk_items=8)

    assert counts.tolist() == oracle([ids]) and received == 160


def test_the_numpy_magic_is_only_checked_at_the_start_of_the_shard(tmp_path):
    magic = [0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59, 1, 0]
    ids = [1, 2, 3, 4, 5, 6, 7, 8] + magic                   # the second 8-item chunk starts with the magic
    path = write_shard(tmp_path / "a.npy", ids, np.uint8)

    assert cs.count_source(path, np.uint8, 256, chunk_items=8).tolist() == oracle([ids], 256)


def test_a_missing_file_names_the_path(tmp_path):
    with pytest.raises(OSError, match="nao_existe"):
        cs.count_source(str(tmp_path / "nao_existe.npy"), np.uint32, VOCAB)


def test_other_url_schemes_are_rejected():
    with pytest.raises(ValueError, match="esquema 's3'"):
        cs.count_source("s3://bucket/x.npy", np.uint32, VOCAB)


# ---------------------------------------------------------------- dtype by vocabulary

@pytest.mark.parametrize("vocab, dtype", [
    (1, np.uint8), (256, np.uint8), (257, np.uint16), (65536, np.uint16), (65537, np.uint32),
    (100278, np.uint32), (2**32, np.uint32), (2**32 + 1, np.uint64),
])
def test_default_dtype_is_the_smallest_unsigned_type_that_holds_the_largest_id(vocab, dtype):
    assert cs.default_dtype(vocab) == np.dtype(dtype)


# ---------------------------------------------------------------- many shards

def test_chunk_size_does_not_change_the_total(shards):
    paths, streams = shards
    for chunk in (1, 5, 1000):
        assert cs.count_sources(paths, np.uint32, VOCAB, chunk_items=chunk).tolist() == oracle(streams)


def test_parallel_counting_equals_serial_counting(shards):
    paths, streams = shards

    serial = cs.count_sources(paths, np.uint32, VOCAB, jobs=1, chunk_items=16)
    parallel = cs.count_sources(paths, np.uint32, VOCAB, jobs=3, chunk_items=16)

    assert serial.tolist() == parallel.tolist() == oracle(streams)


def test_a_failing_shard_in_parallel_mode_names_the_shard(shards, tmp_path):
    paths, _ = shards
    bad = tmp_path / "ruim.npy"
    bad.write_bytes(b"\x01\x02\x03")

    with pytest.raises(ValueError, match=r"ruim\.npy"):
        cs.count_sources([*paths, str(bad)], np.uint32, VOCAB, jobs=2)


def test_repeated_sources_are_counted_once(shards):
    paths, streams = shards

    counts = cs.count_sources([paths[0], paths[1], paths[0]], np.uint32, VOCAB)

    assert counts.tolist() == oracle(streams[:2])


def test_progress_is_logged_once_per_shard(shards):
    paths, streams = shards
    lines = []

    cs.count_sources(paths, np.uint32, VOCAB, log=lines.append)

    assert lines == [f"[{i}/4] {path}: {len(ids)} tokens" for i, (path, ids) in enumerate(zip(paths, streams), 1)]


# ---------------------------------------------------------------- URLs

def test_a_url_is_streamed_and_counted(server, shards):
    paths, streams = shards
    server.files["/a.npy"] = Path(paths[1]).read_bytes()

    counts = cs.count_source(f"{server.url}/a.npy", np.uint32, VOCAB, chunk_items=9)

    assert counts.tolist() == oracle([streams[1]])
    assert server.hits["/a.npy"] == 1


def test_urls_and_local_files_can_be_mixed(server, shards):
    paths, streams = shards
    server.files["/b.npy"] = Path(paths[1]).read_bytes()

    counts = cs.count_sources([paths[0], f"{server.url}/b.npy"], np.uint32, VOCAB)

    assert counts.tolist() == oracle(streams[:2])


def test_a_truncated_transfer_is_retried_and_not_counted_twice(server, shards):
    paths, streams = shards
    server.files["/a.npy"] = Path(paths[1]).read_bytes()
    server.drop["/a.npy"] = 1

    counts = cs.count_source(f"{server.url}/a.npy", np.uint32, VOCAB, chunk_items=9, retries=2, retry_delay=0)

    assert counts.tolist() == oracle([streams[1]])
    assert server.hits["/a.npy"] == 2


def test_a_transfer_cut_inside_an_item_is_still_a_transient_error(server):
    ids = list(range(11))                                    # 44 bytes; the cut at 22 bytes splits an item
    server.files["/a.npy"] = np.asarray(ids, dtype=np.uint32).tobytes()
    server.drop["/a.npy"] = 1

    counts = cs.count_source(f"{server.url}/a.npy", np.uint32, VOCAB, retries=1, retry_delay=0)

    assert counts.tolist() == oracle([ids])
    assert server.hits["/a.npy"] == 2


def test_a_truncated_transfer_without_retries_fails_loudly(server, shards):
    paths, _ = shards
    server.files["/a.npy"] = Path(paths[1]).read_bytes()
    server.drop["/a.npy"] = 1

    with pytest.raises(ValueError, match="incompleta"):
        cs.count_source(f"{server.url}/a.npy", np.uint32, VOCAB, retries=0)
    assert server.hits["/a.npy"] == 1


def test_retries_are_bounded(server, shards):
    paths, _ = shards
    server.files["/a.npy"] = Path(paths[1]).read_bytes()
    server.drop["/a.npy"] = 99

    with pytest.raises(ValueError, match="3 tentativas"):
        cs.count_source(f"{server.url}/a.npy", np.uint32, VOCAB, retries=2, retry_delay=0)
    assert server.hits["/a.npy"] == 3


@pytest.mark.parametrize("code", [408, 425, 429, 500, 502, 503, 504])
def test_transient_http_statuses_are_retried(server, shards, code):
    paths, streams = shards
    server.files["/a.npy"] = Path(paths[1]).read_bytes()
    server.status["/a.npy"] = [code, code]

    counts = cs.count_source(f"{server.url}/a.npy", np.uint32, VOCAB, retries=2, retry_delay=0)

    assert counts.tolist() == oracle([streams[1]])
    assert server.hits["/a.npy"] == 3


@pytest.mark.parametrize("code", [400, 401, 403, 404, 410])
def test_permanent_http_statuses_fail_fast_without_retrying(server, code):
    server.status["/a.npy"] = [code, code]

    with pytest.raises(ValueError, match=str(code)):
        cs.count_source(f"{server.url}/a.npy", np.uint32, VOCAB, retries=3, retry_delay=0)
    assert server.hits["/a.npy"] == 1


def test_retries_back_off_exponentially_and_do_not_sleep_after_the_last_attempt(server, shards, monkeypatch):
    paths, _ = shards
    server.files["/a.npy"] = Path(paths[1]).read_bytes()
    server.drop["/a.npy"] = 99
    sleeps = []
    monkeypatch.setattr(cs.time, "sleep", sleeps.append)

    with pytest.raises(ValueError):
        cs.count_source(f"{server.url}/a.npy", np.uint32, VOCAB, retries=3, retry_delay=0.5)

    assert sleeps == [0.5, 1.0, 2.0]


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_jobs_really_count_shards_at_the_same_time(server, shards):
    paths, streams = shards
    for name, path in (("/a.npy", paths[0]), ("/b.npy", paths[1])):
        server.files[name] = Path(path).read_bytes()
    server.barrier = threading.Barrier(2, timeout=5)         # one request completes only if the other is in flight

    counts = cs.count_sources([f"{server.url}/a.npy", f"{server.url}/b.npy"], np.uint32, VOCAB, jobs=2)

    assert counts.tolist() == oracle(streams[:2])


def test_a_url_with_a_partial_last_item_is_rejected_without_retrying(server):
    server.files["/a.npy"] = np.arange(5, dtype=np.uint32).tobytes() + b"\x01"

    with pytest.raises(ValueError, match="multiplo de 4"):
        cs.count_source(f"{server.url}/a.npy", np.uint32, VOCAB, chunk_items=2, retries=3, retry_delay=0)
    assert server.hits["/a.npy"] == 1


# ---------------------------------------------------------------- resumable state

def test_the_state_resumes_without_reading_finished_shards_again(shards, tmp_path):
    paths, streams = shards
    state = tmp_path / "state.npz"

    first = cs.count_sources(paths[:2], np.uint32, VOCAB, state=state, state_interval=0)
    assert first.tolist() == oracle(streams[:2])
    for path in paths[:2]:
        Path(path).unlink()                                  # a finished shard must not be opened again

    full = cs.count_sources(paths, np.uint32, VOCAB, state=state, state_interval=0)

    assert full.tolist() == oracle(streams)
    assert not list(tmp_path.glob("*.tmp"))


def test_a_failing_shard_keeps_the_finished_ones_in_the_state(shards, tmp_path):
    paths, streams = shards
    bad = tmp_path / "bad.npy"
    bad.write_bytes(b"\x01\x02\x03")
    state = tmp_path / "state.npz"
    sources = [paths[0], str(bad), paths[1]]

    with pytest.raises(ValueError, match=r"bad\.npy"):
        cs.count_sources(sources, np.uint32, VOCAB, state=state, state_interval=1e9)
    Path(paths[0]).unlink()                                  # saved in the state, so not needed again
    repaired = [3, 3, 3]
    write_shard(bad, repaired)

    counts = cs.count_sources(sources, np.uint32, VOCAB, state=state, state_interval=1e9)

    assert counts.tolist() == oracle([streams[0], repaired, streams[1]])


def test_parallel_counting_with_a_state_resumes_too(shards, tmp_path):
    paths, streams = shards
    state = tmp_path / "state.npz"

    cs.count_sources(paths, np.uint32, VOCAB, jobs=2, state=state, state_interval=0)
    for path in paths:
        Path(path).unlink()

    assert cs.count_sources(paths, np.uint32, VOCAB, jobs=2, state=state).tolist() == oracle(streams)


def test_the_state_is_written_while_counting_not_only_at_the_end(shards, tmp_path):
    paths, _ = shards
    state = tmp_path / "state.npz"
    seen = []

    cs.count_sources(paths, np.uint32, VOCAB, state=state, state_interval=0, log=lambda line: seen.append(state.exists()))
    assert seen == [False, True, True, True]                 # the log of shard k comes after the save of shard k-1

    seen.clear()
    state.unlink()
    cs.count_sources(paths, np.uint32, VOCAB, state=state, state_interval=1e9, log=lambda line: seen.append(state.exists()))
    assert seen == [False] * 4 and state.exists()            # a long interval defers the saves to the end


def test_a_state_with_counts_of_the_wrong_shape_is_rejected(shards, tmp_path):
    paths, _ = shards
    state = tmp_path / "state.npz"
    np.savez(state, counts=np.zeros(3, dtype=np.int64), done=np.array([], dtype=str), vocab=VOCAB,
             dtype=np.dtype(np.uint32).str)

    with pytest.raises(ValueError, match="estado"):
        cs.count_sources(paths, np.uint32, VOCAB, state=state)


def test_a_state_whose_recorded_vocabulary_disagrees_is_rejected_even_with_the_right_shape(shards, tmp_path):
    paths, _ = shards
    state = tmp_path / "state.npz"
    np.savez(state, counts=np.zeros(VOCAB, dtype=np.int64), done=np.array([], dtype=str), vocab=VOCAB + 1,
             dtype=np.dtype(np.uint32).str)

    with pytest.raises(ValueError, match=f"V={VOCAB + 1}"):
        cs.count_sources(paths, np.uint32, VOCAB, state=state)


def test_a_state_from_another_vocabulary_or_dtype_is_rejected(shards, tmp_path):
    paths, _ = shards
    state = tmp_path / "state.npz"
    cs.count_sources(paths[:1], np.uint32, VOCAB, state=state)

    with pytest.raises(ValueError, match="estado.*V=50"):
        cs.count_sources(paths, np.uint32, VOCAB + 10, state=state)
    with pytest.raises(ValueError, match="estado.*dtype"):
        cs.count_sources(paths, np.uint16, VOCAB, state=state)


def test_a_state_with_shards_outside_the_list_is_rejected(shards, tmp_path):
    paths, _ = shards
    state = tmp_path / "state.npz"
    cs.count_sources(paths[:2], np.uint32, VOCAB, state=state)

    with pytest.raises(ValueError, match="estado.*fora da lista"):
        cs.count_sources(paths[:1], np.uint32, VOCAB, state=state)


def test_an_unreadable_state_is_reported(shards, tmp_path):
    paths, _ = shards
    state = tmp_path / "state.npz"
    state.write_bytes(b"lixo")

    with pytest.raises(ValueError, match="estado.*ilegivel"):
        cs.count_sources(paths, np.uint32, VOCAB, state=state)


# ---------------------------------------------------------------- list files (OLMo-core mixes)

def test_read_list_accepts_plain_and_mix_lines(tmp_path):
    listing = tmp_path / "mix.txt"
    listing.write_text("# comentario\n\nweb,pre/{TOKENIZER}/x/000000.npy\nsolto/1.npy\n   \nweb,pre/{TOKENIZER}/x/000001.npy\n")

    assert cs.read_list(listing, base_dir="https://host", tokenizer_id="org/tok") == [
        "https://host/pre/org/tok/x/000000.npy",
        "https://host/solto/1.npy",
        "https://host/pre/org/tok/x/000001.npy",
    ]


def test_read_list_joins_base_dir_the_way_olmo_core_does(tmp_path):
    listing = tmp_path / "mix.txt"
    listing.write_text("a,pre/{TOKENIZER}/0.npy\n")

    assert cs.read_list(listing, base_dir="https://host/", tokenizer_id="t") == ["https://host/pre/t/0.npy"]
    assert cs.read_list(listing, base_dir="/dados", tokenizer_id="t") == ["/dados/pre/t/0.npy"]
    assert cs.read_list(listing, tokenizer_id="t") == ["pre/t/0.npy"]


def test_read_list_needs_the_tokenizer_id_for_the_placeholder(tmp_path):
    listing = tmp_path / "mix.txt"
    listing.write_text("a,pre/{TOKENIZER}/0.npy\n")

    with pytest.raises(ValueError, match="TOKENIZER"):
        cs.read_list(listing)


def test_read_list_rejects_ambiguous_lines_with_their_number(tmp_path):
    listing = tmp_path / "mix.txt"
    listing.write_text("ok.npy\nrotulo,com,virgulas.npy\n")

    with pytest.raises(ValueError, match=r"mix\.txt.*linha 2"):
        cs.read_list(listing)


# ---------------------------------------------------------------- the tree record

def test_the_record_is_what_build_tree_would_write_plus_provenance(build_tree_module):
    counts = np.array([5, 0, 3, 0, 9, 1, 0, 2], dtype=np.int64)

    record = cs.build_record(counts, tokenizer="org/tok", source="meus shards", shards=3)

    base = build_tree_module.build(counts.tolist())
    assert {key: record[key] for key in base} == base
    assert (record["tokenizer"], record["source"], record["shards"]) == ("org/tok", "meus shards", 3)
    assert json.loads(json.dumps(record)) == record          # plain Python types only


def test_the_record_omits_the_tokenizer_when_it_is_unknown(build_tree_module):
    record = cs.build_record(np.array([3, 1, 2]), tokenizer=None, source="s", shards=1)

    assert "tokenizer" not in record


def test_the_record_reports_the_depth_without_the_unseen_ids(build_tree_module):
    record = cs.build_record(np.array([0, 0, 1, 2, 4, 8, 16]), tokenizer=None, source="s", shards=1)

    assert record["depth_seen_only"] == 4                    # 1, 2, 4, 8, 16: a chain with no ties
    assert record["depth"] > record["depth_seen_only"]       # the weight-1 unseen IDs hang below it


def test_a_single_seen_token_has_depth_one(build_tree_module):
    assert cs.build_record(np.array([0, 0, 5]), tokenizer=None, source="s", shards=1)["depth_seen_only"] == 1


def test_importing_the_counter_does_not_import_torch():
    code = "import sys, count_shards; sys.exit(1 if 'torch' in sys.modules else 0)"

    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)

    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------- command line

def test_cli_writes_the_tree_for_the_shards(shards, tmp_path, capsys, build_tree_module):
    paths, streams = shards
    out = tmp_path / "saida" / "tree.json"

    assert run("-V", VOCAB, "-d", "uint32", "-j", 1, "-o", out, "--tokenizer", "org/tok", *paths) == 0

    captured = capsys.readouterr()
    assert captured.out.strip() == str(out.resolve())
    tree = build_tree_module.load_tree(out)
    expected = oracle(streams)
    assert tree["counts"] == expected and tree["tokens"] == sum(expected) and tree["vocab"] == VOCAB
    assert tree["tokenizer"] == "org/tok" and tree["shards"] == 4 and tree["source"] == "shards: 4 arquivos"
    token_partition = pytest.importorskip("token_partition")
    assert tree["codes"] == token_partition.huffman_codes(expected)
    assert f"arvore: V={VOCAB} tokens={sum(expected)} profundidade={tree['depth']}" in captured.err
    assert f"profundidade so com os IDs vistos={tree['depth_seen_only']}" in captured.err
    assert f"{tree['depth'] - tree['depth_seen_only']} camadas" in captured.err
    assert f"[4/4] {paths[3]}" in captured.err


def test_cli_source_can_be_overridden(shards, tmp_path, build_tree_module):
    paths, _ = shards
    out = tmp_path / "t.json"

    run("-V", VOCAB, "-d", "uint32", "-j", 1, "-o", out, "--source", "dolma3 amostra", *paths)

    assert build_tree_module.load_tree(out)["source"] == "dolma3 amostra"


@pytest.mark.parametrize("vocab, dtype", [(200, np.uint8), (300, np.uint16), (70000, np.uint32)])
def test_cli_picks_the_dtype_from_the_vocabulary(tmp_path, build_tree_module, vocab, dtype):
    ids = [0, vocab - 1, vocab - 1, 5]
    path = write_shard(tmp_path / "a.npy", ids, dtype)
    out = tmp_path / "t.json"

    assert run("-V", vocab, "-j", 1, "-o", out, path) == 0

    counts = build_tree_module.load_tree(out)["counts"]
    assert counts[vocab - 1] == 2 and counts[0] == 1 and counts[5] == 1 and sum(counts) == 4


def test_cli_reads_a_mix_file_with_base_dir_and_tokenizer_id(tmp_path, build_tree_module):
    base = tmp_path / "dados"
    (base / "pre" / "tok").mkdir(parents=True)
    streams = [[1, 2, 2, 3], [3, 3, 4]]
    for i, ids in enumerate(streams):
        write_shard(base / "pre" / "tok" / f"{i:06d}.npy", ids)
    mix = tmp_path / "mix.txt"
    mix.write_text("# rotulo,caminho\nweb,pre/{TOKENIZER}/000000.npy\nweb,pre/{TOKENIZER}/000001.npy\n")
    out = tmp_path / "t.json"

    assert run("-V", 8, "-d", "uint32", "-j", 1, "--list", mix, "--base-dir", base, "--tokenizer-id", "tok", "-o", out) == 0

    assert build_tree_module.load_tree(out)["counts"] == oracle(streams, 8)


def test_cli_counts_a_repeated_shard_once(shards, tmp_path, build_tree_module):
    paths, streams = shards
    out = tmp_path / "t.json"

    run("-V", VOCAB, "-d", "uint32", "-j", 1, "-o", out, paths[0], paths[1], paths[0])

    tree = build_tree_module.load_tree(out)
    assert tree["shards"] == 2 and tree["source"] == "shards: 2 arquivos" and tree["counts"] == oracle(streams[:2])


def test_cli_passes_the_retries_option_to_url_counting(server, shards, tmp_path, monkeypatch, build_tree_module):
    paths, streams = shards
    for name in ("/a.npy", "/b.npy"):
        server.files[name] = Path(paths[1]).read_bytes()
    server.drop["/a.npy"], server.drop["/b.npy"] = 2, 3
    monkeypatch.setattr(cs.time, "sleep", lambda seconds: None)
    out = tmp_path / "t.json"
    args = ["-V", VOCAB, "-d", "uint32", "-j", 1, "--retries", 2, "-o", out]

    assert run(*args, f"{server.url}/a.npy") == 0            # two failures fit in 2 retries
    assert build_tree_module.load_tree(out)["counts"] == oracle([streams[1]])
    with pytest.raises(SystemExit) as excinfo:
        run(*args, f"{server.url}/b.npy")                    # three failures do not
    assert excinfo.value.code == 1 and server.hits["/b.npy"] == 3


def test_cli_state_makes_a_rerun_read_nothing(shards, tmp_path, build_tree_module):
    paths, _ = shards
    state, first, second = tmp_path / "state.npz", tmp_path / "a.json", tmp_path / "b.json"
    args = ["-V", VOCAB, "-d", "uint32", "-j", 1, "--state", state, *paths]
    run(*args, "-o", first)
    for path in paths:
        Path(path).unlink()

    assert run(*args, "-o", second) == 0

    assert first.read_text() == second.read_text()


@pytest.mark.parametrize("extra", [
    ["-j", "0"], ["--retries", "-1"], ["--chunk-mb", "0"], ["-V", "0"],
    ["-V", "70000", "-d", "uint16"],                         # the dtype cannot hold the largest ID
    ["--base-dir", "x"], ["--tokenizer-id", "x"],            # only meaningful with --list
])
def test_cli_rejects_invalid_options(shards, tmp_path, extra):
    paths, _ = shards
    with pytest.raises(SystemExit) as excinfo:
        run("-V", VOCAB, "-d", "uint32", *extra, "-o", tmp_path / "t.json", paths[0])
    assert excinfo.value.code == 2


def test_cli_needs_at_least_one_source(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        run("-V", VOCAB, "-o", tmp_path / "t.json")
    assert excinfo.value.code == 2


def test_cli_runtime_failures_exit_with_one_and_name_the_file(tmp_path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        run("-V", VOCAB, "-d", "uint32", "-j", 1, "-o", tmp_path / "t.json", tmp_path / "nao_existe.npy")
    assert excinfo.value.code == 1
    assert "count_shards.py:" in capsys.readouterr().err
    assert not (tmp_path / "t.json").exists()


def test_cli_missing_or_malformed_list_files_exit_with_one(tmp_path, capsys):
    bad = tmp_path / "ruim.txt"
    bad.write_text("a,b,c\n")
    for listing in (tmp_path / "nao_existe.txt", bad):
        with pytest.raises(SystemExit) as excinfo:
            run("-V", VOCAB, "-d", "uint32", "-o", tmp_path / "t.json", "--list", listing)
        assert excinfo.value.code == 1
        assert listing.name in capsys.readouterr().err


def test_cli_refuses_to_build_a_tree_from_zero_tokens(tmp_path, capsys):
    empty = write_shard(tmp_path / "e.npy", [], np.uint32)

    with pytest.raises(SystemExit) as excinfo:
        run("-V", VOCAB, "-d", "uint32", "-j", 1, "-o", tmp_path / "t.json", empty)
    assert excinfo.value.code == 1
    assert "nenhum token" in capsys.readouterr().err


def test_a_tree_made_from_shards_feeds_attention_matrix(shards, tmp_path, build_tree_module):
    attention_matrix = pytest.importorskip("attention_matrix")
    paths, streams = shards
    tree = tmp_path / "tree.json"
    run("-V", VOCAB, "-d", "uint32", "-j", 1, "-o", tree, *paths)
    ids = tmp_path / "ids.txt"
    ids.write_text(" ".join(str(token) for token in streams[1][:12]))
    png = tmp_path / "matriz.png"

    assert attention_matrix.main(["--tree", str(tree), "--ids", str(ids), "-t", "8", "-o", str(png)]) == 0

    assert png.stat().st_size > 0
