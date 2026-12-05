"""Mutantes de attention_matrix.py (mascaras, figura e linha de comando)."""

TESTES = {
    'attention_matrix.py': ['test_attention_matrix.py', 'test_attention_matrix_tree.py'],
}

# (arquivo, nome, trecho original, trecho mutante): o trecho original precisa aparecer uma unica vez
MUTANTES = [
    ('attention_matrix.py', 'window: alvo final some (sem +1)', 'return ids[start:start + length + 1]', 'return ids[start:start + length]'),
    ('attention_matrix.py', 'window: ignora --start', 'return ids[start:start + length + 1]', 'return ids[:length + 1]'),
    ('attention_matrix.py', 'window: fora por um na fronteira', 'if start < 0 or start + length + 1 > len(ids):', 'if start < 0 or start + length > len(ids):'),
    ('attention_matrix.py', 'window: start negativo aceito', 'if start < 0 or start + length + 1 > len(ids):', 'if start + length + 1 > len(ids):'),
    ('attention_matrix.py', 'encode_text: tokens especiais ligados', 'tokenizer(text, add_special_tokens=False)', 'tokenizer(text)'),
    ('attention_matrix.py', 'tree_case: ID == V aceito', 'if not 0 <= identifier < len(codes)]', 'if not 0 <= identifier <= len(codes)]'),
    ('attention_matrix.py', 'tree_case: ID negativo aceito', 'if not 0 <= identifier < len(codes)]', 'if not identifier < len(codes)]'),
    ('attention_matrix.py', 'tree_case: entradas e alvos trocados', 'make_case(codes, ids[:-1], ids[1:], [str(identifier)', 'make_case(codes, ids[1:], ids[:-1], [str(identifier)'),
    ('attention_matrix.py', 'tree_case: unidade palavras', 'unit="tokens", window_source', 'unit="palavras", window_source'),
    ('attention_matrix.py', 'tree_case: ignora a variante', '[str(identifier) for identifier in range(len(codes))], variant,', '[str(identifier) for identifier in range(len(codes))], "tree",'),
    ('attention_matrix.py', 'tree_case: corpus_tokens errado', 'corpus_tokens = tree["tokens"] if "tokens" in tree else sum(tree["counts"])', 'corpus_tokens = 0'),
    ('attention_matrix.py', 'read_ids: negativo aceito (JSON)', 'isinstance(value, int) and not isinstance(value, bool) and value >= 0', 'isinstance(value, int) and not isinstance(value, bool)'),
    ('attention_matrix.py', 'read_ids: bool aceito', 'isinstance(value, int) and not isinstance(value, bool) and value >= 0', 'isinstance(value, int) and value >= 0'),
    ('attention_matrix.py', 'read_ids: lista vazia aceita', '    if not values:\n        raise ValueError("nenhum ID no arquivo")\n', ''),
    ('attention_matrix.py', 'read_ids: so espaco separa', 're.split(r"[\\s,]+", stripped)', 're.split(r"\\s+", stripped)'),
    ('attention_matrix.py', 'check: --ids sem --tree', '("--ids", args.ids), ', ''),
    ('attention_matrix.py', 'check: --start sem --tree', ', ("--start", args.start)', ''),
    ('attention_matrix.py', 'check: --tokenizer sem --tree', '("--tokenizer", args.tokenizer), ', ''),
    ('attention_matrix.py', 'check: texto e ids juntos', '    elif args.ids and args.text_file:\n        parser.error(', '    elif False:\n        parser.error('),
    ('attention_matrix.py', 'check: nem texto nem ids', '    elif not args.ids and not args.text_file:\n        parser.error(', '    elif False:\n        parser.error('),
    ('attention_matrix.py', 'check: ids com --tokenizer', '    elif args.ids and args.tokenizer:\n        parser.error(', '    elif False:\n        parser.error('),
    ('attention_matrix.py', '_start: negativo aceito', '    if number < 0:\n        raise argparse.ArgumentTypeError("--start deve ser >= 0")\n', ''),
    ('attention_matrix.py', 'token_case: tokenizador da CLI ignorado', 'name = args.tokenizer or tree.get("tokenizer")', 'name = tree.get("tokenizer") or args.tokenizer'),
    ('attention_matrix.py', 'token_case: vocab igual rejeitado', 'if len(tokenizer) > tree["vocab"]:', 'if len(tokenizer) >= tree["vocab"]:'),
    ('attention_matrix.py', 'token_case: sem checar vocab', 'if len(tokenizer) > tree["vocab"]:', 'if False:'),
    ('attention_matrix.py', 'token_case: --start ignorado', 'start = args.start or 0', 'start = 0'),
    ('attention_matrix.py', 'token_case: variante ignorada', 'window(stream, args.length, start), args.variant, window_start', 'window(stream, args.length, start), "tree", window_start'),
    ('attention_matrix.py', 'token_case: origem da janela', 'window_source=origin)', 'window_source="")'),
    ('attention_matrix.py', 'load_tokenizer: sem dica de --ids', ' ou passe --ids com os IDs da janela', ''),
    ('attention_matrix.py', 'scale_lines: sem linha do tokenizador', '    if case.tokenizer:\n        lines.append(', '    if False:\n        lines.append('),
    ('attention_matrix.py', 'shorten: sem encurtar', '    if len(text) <= limit:\n        return text\n', '    return text\n'),
    ('attention_matrix.py', 'panel_b: titulo sem unidade', 'V = {_pt_integer(len(case.vocab))} {case.unit}, D', 'V = {_pt_integer(len(case.vocab))} palavras, D'),
    ('attention_matrix.py', 'report: sem tokenizador/fonte', 'if args.tree and value)', 'if False)'),
    ('attention_matrix.py', 'stats: porcentagem inteira de novo', "{_pt_percent(stats['full_share'])} são lidas", "{_pt_number(100 * stats['full_share'], 0)}% são lidas"),
    ('attention_matrix.py', 'percent: sempre inteiro', '1 if round(value, 1) < 10 else 0', '0'),
    ('attention_matrix.py', 'percent: sempre uma casa', '1 if round(value, 1) < 10 else 0', '1'),
    ('attention_matrix.py', 'percent: limiar no valor cru', '1 if round(value, 1) < 10 else 0', '1 if value < 10 else 0'),
    ('attention_matrix.py', 'fonte: sem filtro', 'return [name for name in names if name in installed] or ["DejaVu Sans"]', 'return names'),
    ('attention_matrix.py', 'fonte: sem reserva', 'if name in installed] or ["DejaVu Sans"]', 'if name in installed] or []'),
    ('attention_matrix.py', 'fonte: FONT sem filtro', 'FONT = _available(["Inter", "DejaVu Sans"])', 'FONT = ["Inter", "DejaVu Sans"]'),
    ('attention_matrix.py', 'main: --tree ignorado', '    if args.tree:\n        return _token_case(args), ', '    if False:\n        return _token_case(args), '),
]

# mutantes que sobrevivem por serem equivalentes (o comportamento observavel nao muda), com o motivo
EQUIVALENTES = {
}
