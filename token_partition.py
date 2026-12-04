#!/usr/bin/env python3
"""
token_partition - particao do vocabulario em 2^d grupos de massa igual.

Consome o dataset `epfml/FineWeb2-HQ` por streaming, conta a frequencia de cada
ID de token de um tokenizer do Hugging Face e atribui a cada ID um codigo de
`d` bits por bisseccao recursiva balanceada por massa (LPT): em cada divisao os
tokens entram, do mais frequente ao menos frequente, sempre no lado mais leve.
Compara o balanco com a arvore de Huffman truncada na mesma profundidade e com
sorteios aleatorios, e mede a relacao entre ID e frequencia. Exporta tambem o
codigo de Huffman de cada ID e as estatisticas por nivel da arvore: o bit k do
codigo e a decisao do roteador da camada k+1 (a camada 1 usa a raiz).

Uso:
  token_partition.py [-m MODELO] [-c CONFIG] [-d PROFUNDIDADE] [-o SAIDA]
                     [--max-docs N] [--max-chars N] [--seed N]

  -m, --model     Tokenizer no Hugging Face (padrao: Qwen/Qwen2.5-7B).
  -c, --config    Configuracao do dataset (padrao: por_Latn).
  -d, --depth     Profundidade da arvore; 2^d grupos (padrao: 3).
  -o, --output    Prefixo dos artefatos (padrao: partition_<config>).
      --max-docs  Numero maximo de documentos (padrao: 100; 0 = sem limite).
      --max-chars Maximo de caracteres por documento (padrao: 20000).
      --seed      Semente dos sorteios de comparacao (padrao: 0).
  -h, --help      Mostra esta ajuda.

Convencoes:
  - stdout recebe os caminhos absolutos dos artefatos (JSON e TSV); o relatorio
    vai para stderr.
  - Codigo de saida: 0 sucesso, 1 erro de execucao, 2 uso invalido.
"""
import argparse
import heapq
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

from adaptive_dataset import CONFIGS, DATASET, report_table

PROG = "token_partition.py"

DEFAULT_MODEL = "Qwen/Qwen2.5-7B"
MAX_DEPTH = 8
BATCH_DOCS = 64
RANDOM_TRIALS = 30
EMPTY_CONTEXTS = (8, 16, 32, 64, 128)
KEYS_CONTEXT = 512
TOP_TOKENS = 5


def die(message: str, code: int = 1):
    sys.stderr.write(f"{PROG}: {message}\n")
    sys.exit(code)


def load_tokenizer(model: str):
    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError:
        die("modulo 'transformers' ausente. Instale com: pip install transformers")

    try:
        return AutoTokenizer.from_pretrained(model)
    except Exception as exc:
        die(f"falha ao carregar o tokenizer '{model}': {exc}")


def iter_texts(config: str, max_docs: int, max_chars: int):
    """Gera os textos do dataset por streaming, sem acumula-los em memoria."""
    try:
        from datasets import load_dataset
    except ModuleNotFoundError:
        die("modulo 'datasets' ausente. Instale com: pip install datasets")

    try:
        dataset = load_dataset(DATASET, config, split="train", streaming=True)
    except Exception as exc:
        die(f"falha ao abrir o dataset '{DATASET}' (config '{config}'): {exc}")

    produced = 0
    try:
        for example in dataset:
            text = example.get("text") or ""
            if max_chars > 0:
                text = text[:max_chars]
            if not text:
                continue
            yield text
            produced += 1
            if max_docs > 0 and produced >= max_docs:
                break
    except Exception as exc:
        die(f"falha ao ler o dataset: {exc}")


def _update_counts(counts: Counter, tokenizer, batch: list[str]) -> None:
    for ids in tokenizer(batch, add_special_tokens=False)["input_ids"]:
        counts.update(ids)


def count_tokens(tokenizer, texts, batch_size: int = BATCH_DOCS) -> tuple[Counter, int]:
    """Conta a frequencia de cada ID de token; devolve (contagens, documentos)."""
    counts: Counter = Counter()
    documents = 0
    batch: list[str] = []
    for text in texts:
        batch.append(text)
        documents += 1
        if len(batch) >= batch_size:
            _update_counts(counts, tokenizer, batch)
            batch = []
    if batch:
        _update_counts(counts, tokenizer, batch)
    return counts, documents


def _split_two(ids: list[int], counts: list[int]) -> tuple[list[int], list[int]]:
    """LPT: maior contagem primeiro, sempre no lado mais leve.

    Tokens sem ocorrencia entram depois, no lado com menos tokens, para que o
    vocabulario tambem fique equilibrado em numero de IDs.
    """
    seen = sorted((i for i in ids if counts[i] > 0), key=lambda i: (-counts[i], i))
    unseen = sorted(i for i in ids if counts[i] == 0)
    left: list[int] = []
    right: list[int] = []
    left_mass = right_mass = 0
    for i in seen:
        if left_mass <= right_mass:
            left.append(i)
            left_mass += counts[i]
        else:
            right.append(i)
            right_mass += counts[i]
    for i in unseen:
        if len(left) <= len(right):
            left.append(i)
        else:
            right.append(i)
    return left, right


def balanced_groups(counts: list[int], depth: int) -> list[int]:
    """Grupo (0 .. 2^depth - 1) de cada ID, por bisseccao recursiva balanceada.

    Os bits do grupo, do mais ao menos significativo, sao as decisoes da raiz
    para a folha: o grupo de profundidade d de um ID e `grupo >> (depth - d)`.
    """
    groups = [list(range(len(counts)))]
    for _ in range(depth):
        children: list[list[int]] = []
        for members in groups:
            left, right = _split_two(members, counts)
            children.extend((left, right))
        groups = children

    group_of = [0] * len(counts)
    for index, members in enumerate(groups):
        for i in members:
            group_of[i] = index
    return group_of


def group_masses(counts: list[int], group_of: list[int], groups: int) -> list[float]:
    """Fracao da massa de frequencia em cada um dos `groups` grupos."""
    total = sum(counts) or 1
    masses = [0] * groups
    for i, count in enumerate(counts):
        masses[group_of[i]] += count
    return [mass / total for mass in masses]


def _huffman_tree(weights: list[int]) -> tuple[list[int], list[int], list[int], int]:
    """Arvore de Huffman sobre `weights`: (esquerda, direita, pesos dos nos, raiz).

    As folhas sao os indices 0..n-1; a primeira a sair da heap vai para a
    esquerda. O desempate da heap e a ordem de insercao, como em
    huffman_hf_tokenizer.py.
    """
    left = [-1] * len(weights)
    right = [-1] * len(weights)
    node_weight = list(weights)
    heap = [(weight, index, index) for index, weight in enumerate(weights)]
    heapq.heapify(heap)
    order = len(weights)
    while len(heap) > 1:
        weight_a, _, node_a = heapq.heappop(heap)
        weight_b, _, node_b = heapq.heappop(heap)
        node = len(node_weight)
        node_weight.append(weight_a + weight_b)
        left.append(node_a)
        right.append(node_b)
        heapq.heappush(heap, (weight_a + weight_b, order, node))
        order += 1
    return left, right, node_weight, heap[0][2]


def huffman_codes(counts: list[int]) -> list[str]:
    """Codigo de Huffman de cada ID (lista alinhada aos IDs).

    IDs sem ocorrencia entram com peso 1, para que todo ID do vocabulario tenha
    codigo. O bit k (k = 1, 2, ...) e a decisao do nivel k-1 para o nivel k, ou
    seja, a do roteador da camada k+1; a camada 1 usa a raiz (atencao densa).
    """
    left, right, _, root = _huffman_tree([max(count, 1) for count in counts])
    codes = [""] * len(counts)
    stack = [(root, "")]
    while stack:
        node, code = stack.pop()
        if left[node] == -1:
            codes[node] = code or "0"
        else:
            stack.append((right[node], code + "1"))
            stack.append((left[node], code + "0"))
    return codes


def _prefix_nodes(counts: list[int], codes: list[str], level: int) -> dict[str, list]:
    """Nos da profundidade `level`: prefixo -> [massa, e_folha].

    Uma folha mais rasa que `level` continua contando como no (chave = o proprio
    codigo). A raiz (level 0) e um unico no com todos os IDs.
    """
    nodes: dict[str, list] = {}
    for count, code in zip(counts, codes):
        entry = nodes.setdefault(code[:level], [0, len(code) <= level])
        entry[0] += count
    return nodes


def huffman_prefix_masses(counts: list[int], depth: int, codes: list[str] | None = None) -> list[float]:
    """Massas (ordenadas) dos nos da arvore de Huffman na profundidade `depth`.

    A arvore cobre o vocabulario inteiro: a raiz tem todos os IDs e cada folha,
    um so ID. IDs sem ocorrencia sao folhas de massa 0.
    """
    codes = huffman_codes(counts) if codes is None else codes
    total = sum(counts) or 1
    return sorted(mass / total for mass, _ in _prefix_nodes(counts, codes, depth).values())


def huffman_levels(counts: list[int], codes: list[str], max_levels: int | None = None) -> list[dict]:
    """Estatisticas por profundidade da arvore de Huffman (0 = raiz, ate a folha mais funda).

    Por linha: nos, folhas, internos (cada interno precisa de um vetor de
    roteador para descer), massa em folhas e `collision` = soma de massa^2 dos
    nos, a fracao esperada do contexto que uma consulta ve quando seu no contem
    uma chave sorteada do corpus. `max_levels` limita a profundidade.
    """
    total = sum(counts) or 1
    deepest = max(len(code) for code in codes)
    last = deepest if max_levels is None else min(deepest, max_levels)
    rows = []
    for level in range(last + 1):
        nodes = _prefix_nodes(counts, codes, level)
        leaves = sum(1 for _, is_leaf in nodes.values() if is_leaf)
        rows.append({
            "depth": level,
            "nodes": len(nodes),
            "leaves": leaves,
            "internal": len(nodes) - leaves,
            "leaf_mass": sum(mass for mass, is_leaf in nodes.values() if is_leaf) / total,
            "collision": sum((mass / total) ** 2 for mass, _ in nodes.values()),
        })
    return rows


def _average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        average = (start + end) / 2 + 1
        for position in range(start, end + 1):
            ranks[order[position]] = average
        start = end + 1
    return ranks


def spearman_id_vs_frequency(counts: list[int]) -> float:
    """Correlacao de Spearman entre o ID e o posto de frequencia (1 = mais frequente).

    +1 quando os IDs seguem exatamente a ordem de frequencia; -1 quando seguem
    a ordem inversa; 0 se as contagens forem todas iguais.
    """
    id_ranks = [float(i + 1) for i in range(len(counts))]
    frequency_ranks = _average_ranks([-count for count in counts])
    mean = (len(counts) + 1) / 2
    covariance = sum((a - mean) * (b - mean) for a, b in zip(id_ranks, frequency_ranks))
    spread_id = sum((a - mean) ** 2 for a in id_ranks)
    spread_frequency = sum((b - mean) ** 2 for b in frequency_ranks)
    if spread_id == 0 or spread_frequency == 0:
        return 0.0
    return covariance / math.sqrt(spread_id * spread_frequency)


def random_balance(counts: list[int], depth: int, seed: int, trials: int) -> dict[int, tuple[float, float]]:
    """Media, em `trials` sorteios, da menor e da maior massa por profundidade 1..depth."""
    rng = random.Random(seed)
    seen = [count for count in counts if count > 0]
    total = sum(seen) or 1
    groups = 2 ** depth
    sums = {level: [0.0, 0.0] for level in range(1, depth + 1)}
    for _ in range(trials):
        masses = [0] * groups
        for count in seen:
            masses[rng.randrange(groups)] += count
        for level, acc in sums.items():
            width = groups >> level
            merged = [sum(masses[g * width:(g + 1) * width]) / total for g in range(2 ** level)]
            acc[0] += min(merged)
            acc[1] += max(merged)
    return {level: (low / trials, high / trials) for level, (low, high) in sums.items()}


def analyse(counts: list[int], group_of: list[int], depth: int, seed: int) -> dict:
    """Metricas de balanco e da relacao entre ID e frequencia."""
    vocab = len(counts)
    total = sum(counts)
    ranked = sorted(counts, reverse=True)
    heaviest_id = min(range(vocab), key=lambda i: (-counts[i], i))
    random_rows = random_balance(counts, depth, seed, RANDOM_TRIALS)
    codes = huffman_codes(counts)

    rows = []
    for level in range(1, depth + 1):
        nested = [group >> (depth - level) for group in group_of]
        balanced = group_masses(counts, nested, 2 ** level)
        huffman = huffman_prefix_masses(counts, level, codes)
        low, high = random_rows[level]
        rows.append({"method": "bisseccao", "depth": level, "groups": 2 ** level,
                     "min": min(balanced), "max": max(balanced)})
        rows.append({"method": "huffman", "depth": level, "groups": len(huffman),
                     "min": min(huffman), "max": max(huffman)})
        rows.append({"method": f"sorteio (media de {RANDOM_TRIALS})", "depth": level,
                     "groups": 2 ** level, "min": low, "max": high})

    return {
        "total": total,
        "huffman_codes": codes,
        "huffman_levels": huffman_levels(counts, codes),
        "mean_code_length": sum(count * len(code) for count, code in zip(counts, codes)) / total,
        "entropy": -sum(count / total * math.log2(count / total) for count in counts if count > 0),
        "max_code_length": max(len(code) for code in codes),
        "distinct": sum(1 for count in counts if count > 0),
        "spearman": spearman_id_vs_frequency(counts),
        "mass_first_half_ids": sum(counts[:vocab // 2]) / total,
        "mass_first_half_ranks": sum(ranked[:vocab // 2]) / total,
        "heaviest_id": heaviest_id,
        "heaviest_mass": counts[heaviest_id] / total,
        "leaf_masses": group_masses(counts, group_of, 2 ** depth),
        "rows": rows,
    }


def _ratio(low: float, high: float) -> str:
    return "inf" if low == 0 else f"{high / low:.2f}"


def write_report(tokenizer, args, documents: int, counts: list[int], analysis: dict) -> None:
    out = sys.stderr
    vocab = len(counts)
    groups = 2 ** args.depth
    out.write(f"dataset: {DATASET} config={args.config}\n")
    out.write(f"tokenizer: {args.model}  vocabulario: {vocab}\n")
    out.write(f"documentos: {documents}  tokens contados: {analysis['total']}  "
              f"distintos: {analysis['distinct']} "
              f"({100 * analysis['distinct'] / vocab:.1f}% do vocabulario)\n\n")

    out.write("relacao entre ID e frequencia:\n")
    out.write(f"  Spearman(id, posto de frequencia): {analysis['spearman']:+.3f}\n")
    out.write(f"  massa da 1a metade dos IDs:        {100 * analysis['mass_first_half_ids']:.1f}%\n")
    out.write(f"  massa da 1a metade dos postos:     {100 * analysis['mass_first_half_ranks']:.1f}%\n\n")

    out.write("tokens mais frequentes:\n")
    top = sorted(range(vocab), key=lambda i: (-counts[i], i))[:TOP_TOKENS]
    for i in top:
        out.write(f"  id {i:<7} {tokenizer.decode([i])!r:<14} {100 * counts[i] / analysis['total']:.2f}%\n")

    limit = 1 / groups
    verdict = "excede" if analysis["heaviest_mass"] > limit else "cabe em"
    out.write(f"\nmaior token: {100 * analysis['heaviest_mass']:.2f}% da massa; "
              f"1/G = {100 * limit:.2f}% -> {verdict} um grupo")
    out.write(" (balanceamento perfeito impossivel)\n\n" if verdict == "excede" else "\n\n")

    out.write("balanco de massa por grupo (profundidade d, 2^d grupos):\n")
    table = [[row["method"], row["depth"], row["groups"], f"{100 * row['min']:.2f}%",
              f"{100 * row['max']:.2f}%", _ratio(row["min"], row["max"])]
             for row in analysis["rows"]]
    report_table(table, ["metodo", "d", "grupos", "min", "max", "max/min"], out)

    out.write(f"\narvore de Huffman do vocabulario: raiz: {vocab} tokens (camada 1, atencao densa); "
              f"folhas: {vocab}, 1 token cada; vetores de roteador: {vocab - 1}\n")
    out.write(f"profundidade maxima {analysis['max_code_length']}, "
              f"codigo medio {analysis['mean_code_length']:.2f} bits "
              f"(entropia {analysis['entropy']:.2f})\n")
    out.write("niveis da arvore de Huffman (camada = d + 1; o roteador da camada d + 2 "
              "desce de d para d + 1):\n")
    level_table = [[row["depth"], row["nodes"], row["leaves"], row["internal"],
                    f"{100 * row['leaf_mass']:.1f}%", f"{KEYS_CONTEXT * row['collision']:.1f}"]
                   for row in analysis["huffman_levels"]]
    report_table(level_table, ["d", "nos", "folhas", "internos", "massa em folhas",
                               f"chaves visiveis (n={KEYS_CONTEXT})"], out)

    leaf_masses = analysis["leaf_masses"]
    lightest = min(leaf_masses)
    out.write(f"\nchaves esperadas por grupo com n={KEYS_CONTEXT} (profundidade {args.depth}): "
              f"{KEYS_CONTEXT * lightest:.1f} a {KEYS_CONTEXT * max(leaf_masses):.1f}\n")
    out.write(f"grupo mais leve ({100 * lightest:.2f}%) sem nenhuma chave apos n tokens:\n")
    for n in EMPTY_CONTEXTS:
        out.write(f"  n={n:<4} {100 * (1 - lightest) ** n:.2f}%\n")


def write_artifacts(prefix: Path, counts: list[int], group_of: list[int], depth: int,
                    metadata: dict, analysis: dict) -> tuple[Path, Path]:
    """Grava o JSON (resumo, grupos e codigos de Huffman) e o TSV por ID."""
    json_path = prefix.with_name(prefix.name + ".partition.json")
    tsv_path = prefix.with_name(prefix.name + ".partition.tsv")

    payload = dict(metadata)
    for key in ("total", "distinct", "spearman", "mass_first_half_ids",
                "mass_first_half_ranks", "heaviest_id", "heaviest_mass",
                "mean_code_length", "entropy", "max_code_length"):
        payload[key] = analysis[key]
    payload["balance"] = analysis["rows"]
    payload["huffman_levels"] = analysis["huffman_levels"]
    payload["group_of_id"] = group_of
    payload["huffman_code_of_id"] = analysis["huffman_codes"]
    json_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
                         encoding="utf-8")

    codes = analysis["huffman_codes"]
    lines = ["id\tcount\tgroup\tcode\thuffman_code"]
    for i, count in enumerate(counts):
        lines.append(f"{i}\t{count}\t{group_of[i]}\t{group_of[i]:0{depth}b}\t{codes[i]}")
    tsv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, tsv_path


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Particiona o vocabulario em 2^d grupos de massa de frequencia igual.",
        epilog=f"Configs: {', '.join(CONFIGS)}",
    )
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL,
                        help="tokenizer no Hugging Face (padrao: %(default)s)")
    parser.add_argument("-c", "--config", default="por_Latn",
                        help="config do dataset (padrao: %(default)s)")
    parser.add_argument("-d", "--depth", type=int, default=3,
                        help="profundidade da arvore; 2^d grupos (padrao: %(default)s)")
    parser.add_argument("-o", "--output", default=None,
                        help="prefixo dos artefatos (padrao: partition_<config>)")
    parser.add_argument("--max-docs", type=int, default=100,
                        help="maximo de documentos; 0 = sem limite (padrao: %(default)s)")
    parser.add_argument("--max-chars", type=int, default=20000,
                        help="maximo de caracteres por documento (padrao: %(default)s)")
    parser.add_argument("--seed", type=int, default=0,
                        help="semente dos sorteios de comparacao (padrao: %(default)s)")
    args = parser.parse_args(argv)

    if args.config not in CONFIGS:
        die(f"config invalido '{args.config}'. Use um de: {', '.join(CONFIGS)}", 2)
    if not 1 <= args.depth <= MAX_DEPTH:
        die(f"--depth deve estar entre 1 e {MAX_DEPTH}", 2)
    if args.max_docs < 0 or args.max_chars < 0:
        die("--max-docs e --max-chars nao podem ser negativos", 2)

    tokenizer = load_tokenizer(args.model)
    vocab = len(tokenizer)
    counted, documents = count_tokens(
        tokenizer, iter_texts(args.config, args.max_docs, args.max_chars))
    if not counted:
        die("nenhum token contado", 1)
    if max(counted) >= vocab:
        die(f"ID {max(counted)} fora do vocabulario (tamanho {vocab})", 1)
    groups = 2 ** args.depth
    if len(counted) < groups:
        die(f"tokens distintos ({len(counted)}) insuficientes para {groups} grupos", 1)

    counts = [counted.get(i, 0) for i in range(vocab)]
    group_of = balanced_groups(counts, args.depth)
    analysis = analyse(counts, group_of, args.depth, args.seed)
    write_report(tokenizer, args, documents, counts, analysis)

    prefix = Path(args.output) if args.output else Path(f"partition_{args.config}")
    prefix = prefix.with_suffix("")
    metadata = {
        "dataset": DATASET,
        "config": args.config,
        "model": args.model,
        "vocab_size": vocab,
        "documents": documents,
        "depth": args.depth,
        "groups": groups,
        "seed": args.seed,
    }
    for path in write_artifacts(prefix, counts, group_of, args.depth, metadata, analysis):
        sys.stdout.write(f"{path.resolve()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
