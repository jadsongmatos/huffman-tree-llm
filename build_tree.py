#!/usr/bin/env python3
"""
build_tree - cria a arvore de Huffman do vocabulario a partir das frequencias do dataset.

Passo de pre-processamento, independente de modelo e de treino: percorre o corpus com o
tokenizer, anota quantas vezes aparece cada ID de token e monta o codigo de Huffman do
vocabulario inteiro (a raiz tem todos os IDs, cada folha um so; ID sem ocorrencia entra com
peso 1, como em huffman_hf_tokenizer.py). Nada e suavizado nem ajustado a um modelo: a
PROFUNDIDADE da arvore e o criterio do numero de camadas, e o nivel k da arvore e a camada
k+1 (a atencao fica mais seletiva a cada camada).

Uso:
  build_tree.py [-t TOKENIZER] [-c CONFIG] [--text-file ARQ] [--max-docs N] [--max-chars N]
                [--val-docs N] [--vocab-size N] [-o ARVORE.json]

  -t, --tokenizer   Tokenizer no Hugging Face (padrao: HuggingFaceTB/SmolLM3-3B-Base).
  -c, --config      Configuracao do FineWeb2-HQ (padrao: por_Latn).
      --text-file   Corpus local (documentos separados por linha em branco).
      --max-docs    Maximo de documentos (padrao: 5000; 0 = sem limite).
      --max-chars   Maximo de caracteres por documento (padrao: 4000).
      --val-docs    Ultimos documentos reservados e fora da contagem (padrao: 100).
      --vocab-size  Tamanho do vocabulario do modelo, se maior que o do tokenizer.
  -o, --output      Arquivo da arvore (padrao: tree.json).

Saida: o caminho absoluto do JSON em stdout; o resumo (profundidade, codigo medio, entropia)
em stderr. O JSON guarda `counts` e `codes` (um codigo por ID) para o treino reaproveitar.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

import finetune_smol_tree as ft
import token_partition

DEFAULT_TOKENIZER = "HuggingFaceTB/SmolLM3-3B-Base"
KEYS = ("vocab", "depth", "counts", "codes")


def build(counts: list[int]) -> dict:
    """Arvore de Huffman do vocabulario inteiro a partir das contagens (so frequencias)."""
    codes = token_partition.huffman_codes(counts)
    total = sum(counts) or 1
    return {
        "vocab": len(counts),
        "tokens": sum(counts),
        "depth": max(len(code) for code in codes),
        "mean_code_len_bits": sum(c * len(code) for c, code in zip(counts, codes)) / total,
        "entropy_bits": -sum(c / total * math.log2(c / total) for c in counts if c > 0),
        "unseen_tokens": sum(1 for c in counts if c == 0),
        "counts": counts,
        "codes": codes,
    }


def load_tree(path) -> dict:
    """Le uma arvore gravada por este modulo e confere os campos."""
    tree = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [key for key in KEYS if key not in tree]
    if missing:
        raise ValueError(f"arvore sem os campos {missing}")
    if len(tree["codes"]) != tree["vocab"] or len(tree["counts"]) != tree["vocab"]:
        raise ValueError("arvore inconsistente: codigos e contagens precisam ter um por ID")
    return tree


def main(argv=None):
    parser = argparse.ArgumentParser(prog="build_tree.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("-t", "--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("-c", "--config", default="por_Latn")
    parser.add_argument("--text-file", default=None)
    parser.add_argument("--max-docs", type=int, default=5000)
    parser.add_argument("--max-chars", type=int, default=4000)
    parser.add_argument("--val-docs", type=int, default=100)
    parser.add_argument("--vocab-size", type=int, default=0)
    parser.add_argument("-o", "--output", default="tree.json")
    args = parser.parse_args(argv)

    if args.max_docs < 0 or args.max_chars < 0 or args.val_docs < 0 or args.vocab_size < 0:
        ft.die("--max-docs, --max-chars, --val-docs e --vocab-size nao podem ser negativos", 2)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    texts = ft.load_texts(args)
    train_texts = texts[:-args.val_docs] if args.val_docs else texts
    if not train_texts:
        ft.die("nenhum documento de treino (reduza --val-docs)", 1)
    stream = torch.tensor(ft.tokenize(tokenizer, train_texts), dtype=torch.long)
    vocab = max(args.vocab_size, len(tokenizer))
    if int(stream.max()) >= vocab:
        ft.die(f"o tokenizer produziu o ID {int(stream.max())} fora do vocabulario ({vocab})", 1)
    tree = build(torch.bincount(stream, minlength=vocab).tolist())
    tree.update({"tokenizer": args.tokenizer, "source": args.text_file or f"epfml/FineWeb2-HQ:{args.config}",
                 "documents": len(train_texts)})

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(tree, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    sys.stderr.write(f"arvore: V={tree['vocab']} tokens={tree['tokens']} profundidade={tree['depth']} "
                     f"codigo medio={tree['mean_code_len_bits']:.3f} bits (entropia {tree['entropy_bits']:.3f}) "
                     f"sem ocorrencia={tree['unseen_tokens']}\n")
    sys.stdout.write(f"{output.resolve()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
