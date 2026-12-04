#!/usr/bin/env python3
"""
adaptive_dataset - Huffman adaptativo (FGK e Vitter) sobre o FineWeb2-HQ.

Consome o dataset `epfml/FineWeb2-HQ` por streaming, codifica os textos em
UTF-8 (nivel de byte) com os algoritmos FGK e Vitter, e grava a arvore final
em DOT mais um resumo em JSON e TSV. Nao gera PNG: a arvore do dataset e
grande demais para ser renderizada.

Uso:
  adaptive_dataset.py [-c CONFIG] [-a ALGORITMO] [-o SAIDA]
                      [--max-docs N] [--max-chars N]

  -c, --config    Configuracao do dataset (padrao: por_Latn).
  -a, --algorithm Algoritmo: fgk, vitter ou all (padrao: all).
  -o, --output   Prefixo dos artefatos (padrao: adaptive_<config>).
      --max-docs Numero maximo de documentos (padrao: 100).
      --max-chars Numero maximo de caracteres por documento (padrao: 20000).
  -h, --help     Mostra esta ajuda.

Convencoes:
  - stdout recebe os caminhos absolutos dos artefatos gerados; relatorios e
    diagnosticos vao para stderr.
  - Codigo de saida: 0 sucesso, 1 erro de execucao, 2 uso invalido.
"""
import argparse
import json
import sys
from pathlib import Path

PROG = "adaptive_dataset.py"

DATASET = "epfml/FineWeb2-HQ"

CONFIGS = [
    "rus_Cyrl", "cmn_Hani", "deu_Latn", "jpn_Jpan", "spa_Latn", "fra_Latn",
    "ita_Latn", "por_Latn", "pol_Latn", "nld_Latn", "ind_Latn", "tur_Latn",
    "ces_Latn", "arb_Arab", "fas_Arab", "hun_Latn", "swe_Latn", "ell_Grek",
    "dan_Latn", "vie_Latn",
]


def die(message: str, code: int = 1):
    sys.stderr.write(f"{PROG}: {message}\n")
    sys.exit(code)


def load_texts(config: str, max_docs: int, max_chars: int):
    """Le os textos do dataset por streaming."""
    try:
        from datasets import load_dataset
    except ModuleNotFoundError:
        die("modulo 'datasets' ausente. Instale com: pip install datasets")

    try:
        dataset = load_dataset(DATASET, config, split="train", streaming=True)
    except Exception as exc:
        die(f"falha ao abrir o dataset '{DATASET}' (config '{config}'): {exc}")

    texts = []
    total_chars = 0
    try:
        for example in dataset:
            text = example.get("text") or ""
            if max_chars > 0:
                text = text[:max_chars]
            if not text:
                continue
            texts.append(text)
            total_chars += len(text)
            if max_docs > 0 and len(texts) >= max_docs:
                break
    except Exception as exc:
        die(f"falha ao ler o dataset: {exc}")

    if not texts:
        die(f"nenhum documento lido do config '{config}'")
    return texts, total_chars


def static_huffman_bits(data: bytes) -> tuple[int, dict[int, str]]:
    """Huffman estatico de duas passagens, para comparacao."""
    if not data:
        return 0, {}

    frequencies: dict[int, int] = {}
    for byte in data:
        frequencies[byte] = frequencies.get(byte, 0) + 1

    import heapq

    counter = 0
    heap: list[tuple[int, int, object]] = []
    nodes: dict[int, tuple[int, int | None, int | None]] = {}

    for byte, frequency in frequencies.items():
        nodes[counter] = (frequency, byte, None)
        heap.append((frequency, counter, counter))
        counter += 1

    while len(heap) > 1:
        left_weight, _, left_id = heapq.heappop(heap)
        right_weight, _, right_id = heapq.heappop(heap)
        nodes[counter] = (left_weight + right_weight, None, (left_id, right_id))
        heap.append((nodes[counter][0], counter, counter))
        counter += 1

    root_id = heap[0][2]
    codes: dict[int, str] = {}

    def walk(node_id: int, prefix: str) -> None:
        weight, symbol, children = nodes[node_id]
        if children is None:
            codes[symbol] = prefix
            return
        walk(children[0], prefix + "0")
        walk(children[1], prefix + "1")

    walk(root_id, "")
    total = sum(len(codes[byte]) for byte in data)
    return total, codes


def write_artifacts(prefix: Path, algorithm: str, tree, stats, codes, metadata):
    """Grava o DOT, o JSON e o TSV da arvore final."""
    from adaptive_huffman import tree_to_dot

    dot_path = prefix.with_name(prefix.name + f".{algorithm}.dot")
    json_path = prefix.with_name(prefix.name + f".{algorithm}.json")
    tsv_path = prefix.with_name(prefix.name + f".{algorithm}.tsv")

    dot_path.write_text(tree_to_dot(tree, algorithm), encoding="utf-8")

    leaf_rows = []
    codes_sorted = sorted(codes.items(), key=lambda item: (len(item[1]), item[0]))
    for symbol, code in codes_sorted:
        leaf_rows.append({
            "symbol": symbol,
            "symbol_display": chr(symbol) if 32 <= symbol < 127 else f"0x{symbol:02X}",
            "code": code,
            "code_length": len(code),
        })

    summary = dict(metadata)
    summary.update(stats.as_dict())
    summary["leaves"] = leaf_rows
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")

    lines = ["algorithm\tsymbol\tsymbol_display\tcode\tcode_length"]
    for row in leaf_rows:
        lines.append(
            f"{algorithm}\t{row['symbol']}\t{row['symbol_display']}\t"
            f"{row['code']}\t{row['code_length']}"
        )
    tsv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return dot_path, json_path, tsv_path


def report_table(rows, header, stream):
    widths = [len(item) for item in header]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(str(cell)))
    fmt = "  ".join(f"{{:<{width}}}" for width in widths)
    stream.write(fmt.format(*header) + "\n")
    stream.write("  ".join("-" * width for width in widths) + "\n")
    for row in rows:
        stream.write(fmt.format(*[str(cell) for cell in row]) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Huffman adaptativo (FGK/Vitter) sobre o FineWeb2-HQ, via streaming.",
        epilog=f"Configs: {', '.join(CONFIGS)}",
    )
    parser.add_argument("-c", "--config", default="por_Latn",
                        help="config do dataset (padrao: %(default)s)")
    parser.add_argument("-a", "--algorithm", default="all",
                        choices=["fgk", "vitter", "all"],
                        help="algoritmo adaptativo (padrao: %(default)s)")
    parser.add_argument("-o", "--output", default=None,
                        help="prefixo dos artefatos (padrao: adaptive_<config>)")
    parser.add_argument("--max-docs", type=int, default=100,
                        help="maximo de documentos (padrao: %(default)s)")
    parser.add_argument("--max-chars", type=int, default=20000,
                        help="maximo de caracteres por documento (padrao: %(default)s)")
    args = parser.parse_args(argv)

    if args.config not in CONFIGS:
        die(f"config invalido '{args.config}'. Use um de: {', '.join(CONFIGS)}", 2)
    if args.max_docs < 0 or args.max_chars < 0:
        die("--max-docs e --max-chars nao podem ser negativos", 2)

    texts, total_chars = load_texts(args.config, args.max_docs, args.max_chars)
    payload = "".join(texts).encode("utf-8")
    total_bytes = len(payload)

    sys.stderr.write(f"dataset: {DATASET} config={args.config}\n")
    sys.stderr.write(f"documentos: {len(texts)}  caracteres: {total_chars}  "
                     f"bytes UTF-8: {total_bytes}\n\n")

    from adaptive_huffman import FGKCodec, VitterCodec

    algorithms = ["fgk", "vitter"] if args.algorithm == "all" else [args.algorithm]
    codecs = {"fgk": FGKCodec, "vitter": VitterCodec}

    prefix = Path(args.output) if args.output else Path(f"adaptive_{args.config}")
    prefix = prefix.with_suffix("")

    metadata = {
        "dataset": DATASET,
        "config": args.config,
        "documents": len(texts),
        "characters": total_chars,
        "bytes": total_bytes,
    }

    results = []
    artifacts = []
    for algorithm in algorithms:
        codec = codecs[algorithm]()
        bits, stats = codec.encode(payload)
        decoded = codecs[algorithm]().decode(bits)
        if decoded != payload:
            die(f"falha no round-trip do algoritmo {algorithm}", 1)

        tree = codec.export_tree()
        codes = codec.leaf_codes()
        paths = write_artifacts(prefix, algorithm, tree, stats, codes, metadata)
        artifacts.extend(paths)

        fixed_bits = total_bytes * 8
        results.append({
            "algorithm": algorithm,
            "total_bits": stats.total_bits,
            "tree_bits": stats.tree_bits,
            "escape_bits": stats.escape_bits,
            "bits_per_char": stats.total_bits / total_chars if total_chars else 0,
            "bits_per_byte": stats.total_bits / total_bytes if total_bytes else 0,
            "height": stats.tree_height,
            "epl": stats.external_path_length,
            "distinct": stats.distinct_symbols,
            "ratio": fixed_bits / stats.total_bits if stats.total_bits else 0,
        })

    static_bits, _ = static_huffman_bits(payload)
    fixed_bits = total_bytes * 8

    rows = []
    for result in results:
        rows.append([
            result["algorithm"],
            result["total_bits"],
            f"{result['bits_per_char']:.3f}",
            f"{result['bits_per_byte']:.3f}",
            f"{result['ratio']:.3f}x",
            result["height"],
            result["epl"],
            result["distinct"],
        ])
    rows.append([
        "static",
        static_bits,
        f"{static_bits / total_chars:.3f}" if total_chars else "-",
        f"{static_bits / total_bytes:.3f}" if total_bytes else "-",
        f"{fixed_bits / static_bits:.3f}x" if static_bits else "-",
        "-",
        "-",
        len(set(payload)),
    ])

    sys.stderr.write("compressao (bytes UTF-8, escape do O-node incluido):\n")
    report_table(rows, ["alg", "bits", "bits/char", "bits/byte", "taxa", "alt",
                        "EPL", "distintos"], sys.stderr)

    sys.stderr.write("\nescape (bits extras para simbolos novos):\n")
    for result in results:
        sys.stderr.write(f"  {result['algorithm']}: {result['escape_bits']} bits\n")

    for path in artifacts:
        sys.stdout.write(f"{path.resolve()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
