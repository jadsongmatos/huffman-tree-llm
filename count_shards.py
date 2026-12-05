#!/usr/bin/env python3
"""
count_shards - conta a frequencia de cada ID de token em shards ja tokenizados e grava a arvore de Huffman.

Mesmo passo de pre-processamento do build_tree.py, e o mesmo JSON de saida, mas em vez de tokenizar
texto le shards crus, como os `.npy` das misturas do OLMo-core: arrays de inteiros sem sinal SEM
cabecalho (a extensao engana, `np.load` nao abre). Cada shard e lido em blocos (memoria limitada) e
contado com np.bincount; se for uma URL http(s), e transmitido sem gravar em disco. Nada e suavizado
nem ajustado a um modelo: a PROFUNDIDADE da arvore e o criterio do numero de camadas, e ID sem
ocorrencia entra com peso 1, como no build_tree.py.

Uso:
  count_shards.py -V VOCAB [-d DTYPE] [-j N] [--chunk-mb N] [--retries N] [--list ARQ]...
                  [--base-dir DIR] [--tokenizer-id ID] [--tokenizer NOME] [--source TEXTO]
                  [--state ARQ.npz] [-o ARVORE.json] [SHARD ...]

  SHARD             Caminho local ou URL http(s) de um shard.
  -V, --vocab-size  Numero de IDs da arvore (obrigatorio). Use o tamanho real do tokenizador
                    (dolma2: 100278): IDs a mais entram sem ocorrencia, com peso 1, e aprofundam a arvore.
  -d, --dtype       uint8, uint16, uint32 ou uint64 (padrao: o menor que comporta o maior ID,
                    a mesma regra do OLMo-core). Um dtype errado so e pego se o tamanho do arquivo
                    nao bater ou se aparecer ID fora do vocabulario.
  -j, --jobs        Shards contados em paralelo (padrao: o numero de CPUs).
      --chunk-mb    Tamanho do bloco lido de cada vez, por processo (padrao: 64).
      --retries     Novas tentativas de uma URL que falhou no meio (padrao: 3). Erro 4xx nao repete.
      --list        Arquivo com um shard por linha, `CAMINHO` ou `ROTULO,CAMINHO` (o formato das
                    misturas do OLMo-core; `#` comenta). Pode ser repetido.
      --base-dir    Prefixo (diretorio ou URL) colocado antes de cada linha de --list.
      --tokenizer-id  Valor que substitui `{TOKENIZER}` nas linhas de --list.
      --tokenizer   Nome do tokenizador gravado na arvore (o attention_matrix.py o usa por padrao).
      --source      Descricao da origem gravada na arvore (padrao: "shards: N arquivos").
      --state       Arquivo .npz com a contagem parcial: se existir, retoma de onde parou (os shards ja
                    contados nao sao lidos de novo); e regravado durante a contagem e se ela falhar.
  -o, --output      Arquivo da arvore (padrao: tree.json).

Saida: o caminho absoluto do JSON em stdout; o progresso e o resumo (profundidade, codigo medio,
entropia, profundidade so com os IDs vistos) em stderr. O JSON e o do build_tree.py, mais `shards` e
`depth_seen_only` (a profundidade que a arvore teria sem os IDs sem ocorrencia).
"""
import argparse
import http.client
import json
import multiprocessing
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

CHUNK_ITEMS = 16 * 2**20
DTYPES = ("uint8", "uint16", "uint32", "uint64")
NPY_MAGIC = b"\x93NUMPY"
_SCHEME = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*)://")


class _Incomplete(OSError):
    """Transferencia que acabou antes do Content-Length: a biblioteca padrao nao avisa, so devolve menos bytes."""


def die(message: str, code: int = 1):
    sys.stderr.write(f"count_shards.py: {message}\n")
    sys.exit(code)


def default_dtype(vocab: int) -> np.dtype:
    """Menor tipo sem sinal que comporta o maior ID (vocab - 1): a regra do OLMo-core."""
    for name in DTYPES:
        if vocab - 1 <= np.iinfo(name).max:
            return np.dtype(name)
    raise ValueError(f"vocabulario grande demais: {vocab}")


def _odd_size(source: str, size: int, dtype: np.dtype) -> str:
    return (f"{source}: tamanho ({size} bytes) nao e multiplo de {dtype.itemsize} bytes "
            f"(dtype {dtype.name}); confira -d")


def _has_npy_header(buffer: bytearray, size: int) -> bool:
    return size >= 8 and bytes(buffer[:6]) == NPY_MAGIC and buffer[6] in (1, 2, 3)


def _fill(stream, buffer: bytearray) -> int:
    """Le ate encher o buffer ou acabar o fluxo; devolve quantos bytes entraram."""
    view = memoryview(buffer)
    got = 0
    while got < len(view):
        read = stream.readinto(view[got:])
        if not read:
            break
        got += read
    return got


def _bincount(ids: np.ndarray, vocab: int, source: str, position: int) -> np.ndarray:
    """Contagem de um bloco. O maximo e conferido antes: bincount alocaria max+1 posicoes de um ID corrompido."""
    if int(ids.max()) >= vocab:
        bad = int(np.argmax(ids >= vocab))
        raise ValueError(f"{source}: ID {int(ids[bad])} fora do vocabulario (V={vocab}) na posicao {position + bad}")
    return np.bincount(ids.astype(np.intp, copy=False), minlength=vocab)


def _count_stream(stream, source: str, dtype: np.dtype, vocab: int, chunk_items: int, expected=None):
    """Conta os IDs de um fluxo de bytes. Devolve (contagens, bytes lidos)."""
    buffer = bytearray(chunk_items * dtype.itemsize)
    counts = np.zeros(vocab, dtype=np.int64)
    received = position = leftover = 0
    while True:
        got = _fill(stream, buffer)
        if not got:
            break
        if not received and _has_npy_header(buffer, got):
            raise ValueError(f"{source}: tem cabecalho .npy; esta ferramenta le shards crus, sem cabecalho, "
                             f"como os do OLMo-core")
        received += got
        items, leftover = divmod(got, dtype.itemsize)
        if items:
            counts += _bincount(np.frombuffer(buffer, dtype=dtype, count=items), vocab, source, position)
            position += items
        if got < len(buffer):
            break
    if expected is not None and received != expected:
        raise _Incomplete(f"transferencia incompleta: {received} de {expected} bytes")
    if leftover:
        raise ValueError(_odd_size(source, received, dtype))
    return counts, received


def _count_file(path: str, dtype: np.dtype, vocab: int, chunk_items: int) -> np.ndarray:
    size = os.path.getsize(path)
    if size % dtype.itemsize:
        raise ValueError(_odd_size(path, size, dtype))
    with open(path, "rb") as stream:
        return _count_stream(stream, path, dtype, vocab, chunk_items)[0]


def _count_url(url: str, dtype: np.dtype, vocab: int, chunk_items: int, timeout: float) -> np.ndarray:
    request = urllib.request.Request(url, headers={"User-Agent": "count_shards/1.0"})
    with urllib.request.build_opener().open(request, timeout=timeout) as response:
        length = response.headers.get("Content-Length")
        expected = int(length) if length is not None and length.isdigit() else None
        return _count_stream(response, url, dtype, vocab, chunk_items, expected)[0]


def _transient(exc: Exception) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (408, 425, 429) or exc.code >= 500
    return isinstance(exc, (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError, _Incomplete))


def _describe(exc: Exception) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code} {exc.reason}"
    return str(exc) or type(exc).__name__


def _count_url_with_retries(url, dtype, vocab, chunk_items, retries, retry_delay, timeout) -> np.ndarray:
    attempts = retries + 1
    last: Exception = OSError("sem tentativas")
    for attempt in range(attempts):
        try:
            return _count_url(url, dtype, vocab, chunk_items, timeout)
        except (OSError, http.client.HTTPException) as exc:
            if not _transient(exc):
                raise ValueError(f"{url}: {_describe(exc)}") from exc
            last = exc
            if attempt + 1 < attempts:
                time.sleep(retry_delay * 2**attempt)
    word = "tentativa" if attempts == 1 else "tentativas"
    raise ValueError(f"{url}: falhou apos {attempts} {word}: {_describe(last)}") from last


def count_source(source, dtype, vocab: int, chunk_items: int = CHUNK_ITEMS, retries: int = 0,
                 retry_delay: float = 2.0, timeout: float = 60.0) -> np.ndarray:
    """Contagem de um shard (caminho local ou URL http/https): vetor int64 com um contador por ID."""
    source, dtype = str(source), np.dtype(dtype)
    match = _SCHEME.match(source)
    if match is None:
        return _count_file(source, dtype, vocab, chunk_items)
    scheme = match.group(1).lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"{source}: esquema '{scheme}' nao suportado (use http, https ou um caminho local)")
    return _count_url_with_retries(source, dtype, vocab, chunk_items, retries, retry_delay, timeout)


def _job(task):
    source, dtype, vocab, chunk_items, retries, retry_delay = task
    return source, count_source(source, dtype, vocab, chunk_items, retries, retry_delay)


def _iter_counts(pending, jobs, dtype, vocab, chunk_items, retries, retry_delay):
    tasks = [(source, dtype, vocab, chunk_items, retries, retry_delay) for source in pending]
    if jobs <= 1 or len(tasks) <= 1:
        for task in tasks:
            yield _job(task)
        return
    with multiprocessing.Pool(min(jobs, len(tasks))) as pool:
        yield from pool.imap_unordered(_job, tasks)


def _save_state(path, counts: np.ndarray, done: set, vocab: int, dtype: np.dtype) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as handle:
        np.savez(handle, counts=counts, done=np.array(sorted(done), dtype=str), vocab=vocab, dtype=dtype.str)
    os.replace(temporary, path)                              # o estado nunca fica pela metade


def _load_state(path, vocab: int, dtype: np.dtype):
    try:
        with np.load(path, allow_pickle=False) as saved:
            state_vocab, state_dtype = int(saved["vocab"]), str(saved["dtype"])
            counts, done = saved["counts"].astype(np.int64), set(saved["done"].tolist())
    except Exception as exc:                                 # arquivo corrompido ou de outro formato
        raise ValueError(f"estado {path} ilegivel: {exc}") from exc
    if state_vocab != vocab or state_dtype != dtype.str or counts.shape != (vocab,):
        raise ValueError(f"estado {path} foi gravado com V={state_vocab} e dtype {state_dtype}, "
                         f"nao com V={vocab} e dtype {dtype.str}; use outro --state")
    return counts, done


def count_sources(sources, dtype, vocab: int, jobs: int = 1, chunk_items: int = CHUNK_ITEMS, retries: int = 0,
                  retry_delay: float = 2.0, state=None, state_interval: float = 30.0, log=None) -> np.ndarray:
    """Soma a contagem de todos os shards (repetidos contam uma vez). Com `state`, retoma uma contagem interrompida."""
    dtype = np.dtype(dtype)
    unique = list(dict.fromkeys(str(source) for source in sources))
    counts, done = np.zeros(vocab, dtype=np.int64), set()
    if state is not None and Path(state).exists():
        counts, done = _load_state(state, vocab, dtype)
        outside = done - set(unique)
        if outside:
            raise ValueError(f"estado {state} tem {len(outside)} shards fora da lista "
                             f"(ex.: {sorted(outside)[0]}); use um estado novo")
    pending = [source for source in unique if source not in done]
    finished, progressed, last_save = len(unique) - len(pending), False, time.monotonic()
    try:
        for source, shard in _iter_counts(pending, jobs, dtype, vocab, chunk_items, retries, retry_delay):
            counts += shard
            done.add(source)
            finished, progressed = finished + 1, True
            if log is not None:
                log(f"[{finished}/{len(unique)}] {source}: {int(shard.sum())} tokens")
            if state is not None and time.monotonic() - last_save >= state_interval:
                _save_state(state, counts, done, vocab, dtype)
                last_save = time.monotonic()
    finally:
        if state is not None and progressed:
            _save_state(state, counts, done, vocab, dtype)
    return counts


def read_list(path, base_dir: str = "", tokenizer_id: str = "") -> list[str]:
    """Shards de um arquivo de lista, com a mesma montagem de caminho do DataMix.build do OLMo-core."""
    if base_dir and not base_dir.endswith("/"):
        base_dir += "/"
    sources = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        if len(parts) > 2:
            raise ValueError(f"{path}: linha {number}: use CAMINHO ou ROTULO,CAMINHO (virgulas demais)")
        entry = parts[-1].strip()
        if "{TOKENIZER}" in entry:
            if not tokenizer_id:
                raise ValueError(f"{path}: linha {number}: use --tokenizer-id para preencher {{TOKENIZER}}")
            entry = entry.replace("{TOKENIZER}", tokenizer_id)
        sources.append(f"{base_dir}{entry}")
    return sources


def build_record(counts: np.ndarray, tokenizer, source: str, shards: int) -> dict:
    """O JSON do build_tree.py (so frequencias, Huffman puro) mais a origem e a profundidade sem os IDs sem ocorrencia."""
    import build_tree                                        # puxa o torch: so aqui, para o import e os workers ficarem leves
    import token_partition

    values = [int(count) for count in counts]
    tree = build_tree.build(values)
    seen = [count for count in values if count > 0]
    tree["depth_seen_only"] = max(len(code) for code in token_partition.huffman_codes(seen))
    if tokenizer:
        tree["tokenizer"] = tokenizer
    tree.update({"source": source, "shards": shards})
    return tree


def main(argv=None):
    parser = argparse.ArgumentParser(prog="count_shards.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("shards", nargs="*", metavar="SHARD")
    parser.add_argument("-V", "--vocab-size", type=int, required=True)
    parser.add_argument("-d", "--dtype", choices=DTYPES, default=None)
    parser.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--chunk-mb", type=int, default=64)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--list", action="append", default=[], dest="lists")
    parser.add_argument("--base-dir", default="")
    parser.add_argument("--tokenizer-id", default="")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--source", default=None)
    parser.add_argument("--state", default=None)
    parser.add_argument("-o", "--output", default="tree.json")
    args = parser.parse_intermixed_args(argv)

    if args.vocab_size < 1 or args.jobs < 1 or args.chunk_mb < 1 or args.retries < 0:
        parser.error("-V, -j e --chunk-mb devem ser >= 1 e --retries >= 0")
    if (args.base_dir or args.tokenizer_id) and not args.lists:
        parser.error("--base-dir e --tokenizer-id so valem junto com --list")
    dtype = np.dtype(args.dtype) if args.dtype else default_dtype(args.vocab_size)
    if args.vocab_size - 1 > np.iinfo(dtype).max:
        parser.error(f"{dtype.name} nao comporta IDs ate {args.vocab_size - 1}; use -d com um tipo maior")

    try:
        sources = list(args.shards)
        for listing in args.lists:
            sources += read_list(listing, args.base_dir, args.tokenizer_id)
    except (OSError, ValueError) as exc:
        die(str(exc))
    if not sources:
        parser.error("nenhum shard: informe SHARD ou --list com pelo menos uma linha")
    unique = len(dict.fromkeys(sources))

    try:
        counts = count_sources(sources, dtype, args.vocab_size, jobs=args.jobs,
                               chunk_items=max(1, args.chunk_mb * 2**20 // dtype.itemsize), retries=args.retries,
                               state=args.state, log=lambda line: sys.stderr.write(line + "\n"))
    except (OSError, ValueError) as exc:
        die(str(exc))
    if not counts.any():
        die("nenhum token contado (shards vazios?)")

    tree = build_record(counts, args.tokenizer, args.source or f"shards: {unique} arquivos", unique)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(tree, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    sys.stderr.write(f"arvore: V={tree['vocab']} tokens={tree['tokens']} profundidade={tree['depth']} "
                     f"codigo medio={tree['mean_code_len_bits']:.3f} bits (entropia {tree['entropy_bits']:.3f}) "
                     f"sem ocorrencia={tree['unseen_tokens']}\n")
    sys.stderr.write(f"profundidade so com os IDs vistos={tree['depth_seen_only']} (os {tree['unseen_tokens']} IDs sem "
                     f"ocorrencia, com peso 1, acrescentam {tree['depth'] - tree['depth_seen_only']} camadas)\n")
    sys.stdout.write(f"{output.resolve()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
