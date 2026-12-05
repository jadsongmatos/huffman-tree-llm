#!/usr/bin/env python3
"""
executar - teste de mutacao: injeta um defeito por vez e confere que a suite o pega.

Para cada mutante da lista, copia o repositorio para um diretorio temporario, troca o
trecho original (que precisa aparecer uma unica vez no arquivo) pelo mutante e roda os
testes do arquivo com `pytest -x`. Teste que falha = mutante morto; tudo passando =
sobrevivente, ou seja, um defeito que a suite nao enxerga. Mutantes marcados como
equivalentes na lista (o comportamento observavel nao muda) sao relatados a parte.

Uso:
  python tools/mutacao/executar.py LISTA [NOME ...] [--checar] [--timeout S]

LISTA: attention_matrix, count_shards ou tree_attention (mutantes_<LISTA>.py). Com
NOMEs, roda so os mutantes com esses nomes. --checar so confere que cada trecho aparece
uma vez e que o mutante compila, sem rodar testes. Saida: uma linha por mutante e o
resumo; codigo 1 se sobrar sobrevivente nao equivalente ou mutante invalido.
"""
import argparse
import importlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LISTS = ("attention_matrix", "count_shards", "tree_attention")
IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "figuras", "referencias", "tools")


def run(mutants, tests, equivalents, check_only=False, timeout=600):
    killed, survived, equivalent, invalid = 0, [], [], []
    for path, name, old, new in mutants:
        source = (REPO / path).read_text(encoding="utf-8")
        if source.count(old) != 1:
            print(f"?? {name}: o trecho aparece {source.count(old)}x em {path}", flush=True)
            invalid.append(name)
            continue
        mutated = source.replace(old, new)
        try:
            compile(mutated, path, "exec")
        except SyntaxError as exc:
            print(f"?? {name}: o mutante nao compila ({exc.msg})", flush=True)
            invalid.append(name)
            continue
        if check_only:
            print(f"ok         {name}", flush=True)
            continue
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "repo"
            shutil.copytree(REPO, work, ignore=IGNORE)
            (work / path).write_text(mutated, encoding="utf-8")
            try:
                result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *tests[path]],
                                        cwd=work, capture_output=True, text=True, timeout=timeout)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = 1                                       # travar tambem denuncia o defeito
        if code != 0:
            killed += 1
            print(f"morto      {name}", flush=True)
        elif name in equivalents:
            equivalent.append(name)
            print(f"equivalente {name}: {equivalents[name]}", flush=True)
        else:
            survived.append(name)
            print(f"SOBREVIVEU {name}", flush=True)
    return killed, survived, equivalent, invalid


def main(argv=None):
    parser = argparse.ArgumentParser(prog="executar.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("lista", choices=LISTS)
    parser.add_argument("nomes", nargs="*", help="roda so os mutantes com esses nomes")
    parser.add_argument("--checar", action="store_true", help="so confere trechos e compilacao, sem testes")
    parser.add_argument("--timeout", type=float, default=600.0, help="segundos por mutante")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(HERE))
    module = importlib.import_module(f"mutantes_{args.lista}")
    mutants = module.MUTANTES
    if args.nomes:
        known = {name for _, name, _, _ in mutants}
        unknown = [name for name in args.nomes if name not in known]
        if unknown:
            parser.error(f"mutante desconhecido: {unknown[0]}")
        mutants = [m for m in mutants if m[1] in args.nomes]
    killed, survived, equivalent, invalid = run(mutants, module.TESTES, module.EQUIVALENTES, args.checar, args.timeout)
    if args.checar:
        print(f"\n{len(mutants) - len(invalid)} validos, {len(invalid)} invalidos de {len(mutants)}")
    else:
        print(f"\n{killed} mortos, {len(survived)} sobreviventes, {len(equivalent)} equivalentes, "
              f"{len(invalid)} invalidos de {len(mutants)}")
    for name in survived + invalid:
        print("  -", name)
    return 1 if survived or invalid else 0


if __name__ == "__main__":
    sys.exit(main())
