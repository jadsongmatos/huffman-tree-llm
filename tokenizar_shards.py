#!/usr/bin/env python3
"""
tokenizar_shards - tokeniza os parquets de um dataset do Hugging Face em shards crus de IDs (uint32).

Cada parquet de <repo>/<config> (padrao: o portugues do FineWeb2-HQ) vira dois arquivos em --output:

  <nome>.u32       os IDs em uint32, sem cabecalho: o formato que o count_shards.py conta
  <nome>.docs.npy  o inicio de cada documento dentro do .u32 (int64)

O fluxo e o do treino (finetune_smol_tree.tokenize): cada documento sem tokens especiais e com o EOS
no fim; texto vazio fica de fora, como no streaming. So a coluna `text` e lida (no FineWeb2-HQ a
coluna `embeddings` ocupa ~3/4 dos bytes). Cada processo baixa um parquet, tokeniza, grava e apaga o
parquet. A gravacao e atomica (.tmp e rename), e o .u32 vem por ultimo: a presenca dele marca o
shard como pronto, e rodar de novo so faz os que faltam. Um shard que falha e informado sem parar os
outros, e o codigo de saida e 1.

A arvore sai depois, do count_shards.py:
  count_shards.py -V 128256 -d uint32 --state DIR/contagem.npz -o arvore.json DIR/*.u32

Uso:
  tokenizar_shards.py -o DIR [--repo REPO] [-c CONFIG] [-t TOKENIZER] [-j N] [--max-shards N]
                      [--parquet-dir DIR]

Saida: uma linha JSON por shard feito em stdout ({"shard", "docs", "tokens", "segundos"}, ou
{"shard", "erro"}); o resumo em stderr.
"""
import argparse
import itertools
import json
import os
import shutil
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

DEFAULT_REPO = "epfml/FineWeb2-HQ"
DEFAULT_CONFIG = "por_Latn"
DEFAULT_TOKENIZER = "HuggingFaceTB/SmolLM3-3B-Base"
TENTATIVAS = 4


def tokenizar(tokenizer, texts: list[str], batch: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """(IDs em uint32, inicio de cada documento em int64): o fluxo de finetune_smol_tree.tokenize."""
    eos = tokenizer.eos_token_id
    texts = [text for text in texts if text]
    pedacos, comprimentos = [], []
    for start in range(0, len(texts), batch):
        docs = tokenizer(texts[start:start + batch], add_special_tokens=False)["input_ids"]
        if eos is not None:
            docs = [doc + [eos] for doc in docs]
        tamanhos = [len(doc) for doc in docs]
        comprimentos.extend(tamanhos)
        pedacos.append(np.fromiter(itertools.chain.from_iterable(docs), dtype=np.uint32, count=sum(tamanhos)))
    ids = np.concatenate(pedacos) if pedacos else np.zeros(0, dtype=np.uint32)
    inicios = np.zeros(len(comprimentos), dtype=np.int64)
    if comprimentos:
        inicios[1:] = np.cumsum(comprimentos[:-1])
    return ids, inicios


def _gravar_atomico(destino: Path, escrever) -> None:
    parcial = destino.with_name(destino.name + ".tmp")
    with open(parcial, "wb") as arquivo:
        escrever(arquivo)
    parcial.replace(destino)


def processar_parquet(parquet, tokenizer, base) -> dict:
    """Tokeniza a coluna `text` de um parquet e grava <base>.docs.npy e, por ultimo, <base>.u32."""
    import pyarrow.parquet as pq

    inicio = time.time()
    texts = pq.read_table(parquet, columns=["text"]).column("text").to_pylist()
    ids, inicios = tokenizar(tokenizer, [text or "" for text in texts])
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    _gravar_atomico(Path(f"{base}.docs.npy"), lambda arquivo: np.save(arquivo, inicios))
    _gravar_atomico(Path(f"{base}.u32"), lambda arquivo: arquivo.write(ids.tobytes()))
    return {"shard": base.name, "docs": len(inicios), "tokens": int(ids.size), "segundos": round(time.time() - inicio, 1)}


def pronto(base) -> bool:
    return Path(f"{base}.u32").exists() and Path(f"{base}.docs.npy").exists()


def pendentes(nomes: list[str], saida) -> list[str]:
    return [nome for nome in nomes if not pronto(Path(saida) / nome)]


def nomes_remotos(repo: str, config: str) -> list[str]:
    from huggingface_hub import HfApi

    arquivos = HfApi().list_repo_tree(repo, repo_type="dataset", path_in_repo=config)
    return sorted(Path(arquivo.path).stem for arquivo in arquivos if arquivo.path.endswith(".parquet"))


def _baixar(repo: str, arquivo: str, destino: Path) -> Path:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    for tentativa in range(TENTATIVAS):
        try:
            return Path(hf_hub_download(repo, arquivo, repo_type="dataset", local_dir=destino))
        except (EntryNotFoundError, RepositoryNotFoundError):
            raise                                   # nao existe: repetir nao adianta
        except Exception:                           # rede: tenta de novo com espera exponencial
            if tentativa == TENTATIVAS - 1:
                raise
            time.sleep(5 * 2 ** tentativa)


_TOKENIZER = None


def _iniciar(nome_tokenizer: str) -> None:
    global _TOKENIZER
    os.environ["TOKENIZERS_PARALLELISM"] = "false"      # um nucleo por processo: -j decide o paralelismo
    from transformers import AutoTokenizer

    _TOKENIZER = AutoTokenizer.from_pretrained(nome_tokenizer)


def _tarefa(tarefa) -> dict:
    nome, parquet_dir, saida, repo, config = tarefa
    base = Path(saida) / nome
    try:
        if parquet_dir:
            return processar_parquet(Path(parquet_dir) / f"{nome}.parquet", _TOKENIZER, base)
        temporario = Path(saida) / "_baixando" / nome
        try:
            return processar_parquet(_baixar(repo, f"{config}/{nome}.parquet", temporario), _TOKENIZER, base)
        finally:
            shutil.rmtree(temporario, ignore_errors=True)
    except Exception as erro:            # informado na saida e no codigo de retorno; rodar de novo o refaz
        return {"shard": nome, "erro": f"{type(erro).__name__}: {erro}"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tokenizar_shards.py", description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("-o", "--output", required=True, help="pasta dos shards .u32 e .docs.npy")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="dataset no Hugging Face")
    parser.add_argument("-c", "--config", default=DEFAULT_CONFIG, help="subpasta do repo (no FineWeb2-HQ, a lingua)")
    parser.add_argument("-t", "--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("-j", "--jobs", type=int, default=8, help="processos; cada um baixa e tokeniza um parquet")
    parser.add_argument("--max-shards", type=int, default=0, help="so os N primeiros parquets (0 = todos)")
    parser.add_argument("--parquet-dir", default=None, help="le os parquets desta pasta em vez de baixa-los")
    args = parser.parse_args(argv)
    if args.jobs < 1 or args.max_shards < 0:
        parser.error("-j precisa ser >= 1 e --max-shards >= 0")

    if args.parquet_dir:
        nomes = sorted(caminho.stem for caminho in Path(args.parquet_dir).glob("*.parquet"))
    else:
        nomes = nomes_remotos(args.repo, args.config)
    if args.max_shards:
        nomes = nomes[:args.max_shards]
    Path(args.output).mkdir(parents=True, exist_ok=True)
    faltam = pendentes(nomes, args.output)
    print(f"{len(nomes)} parquets: {len(nomes) - len(faltam)} prontos, {len(faltam)} a fazer", file=sys.stderr, flush=True)
    falhas = 0
    if faltam:
        tarefas = [(nome, args.parquet_dir, args.output, args.repo, args.config) for nome in faltam]
        with get_context("spawn").Pool(min(args.jobs, len(tarefas)), _iniciar, (args.tokenizer,)) as pool:
            for registro in pool.imap_unordered(_tarefa, tarefas):
                falhas += "erro" in registro
                print(json.dumps(registro, ensure_ascii=False), flush=True)
    if falhas:
        print(f"{falhas} shards falharam; rode de novo para refaze-los", file=sys.stderr, flush=True)
    return 1 if falhas else 0


if __name__ == "__main__":
    sys.exit(main())
