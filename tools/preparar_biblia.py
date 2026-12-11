#!/usr/bin/env python3
"""preparar_biblia - a Biblia Portuguesa Mundial (dominio publico, eBible.org) como corpus de treino.

Baixa o texto com um versiculo por linha (porbrbsl_vpl.zip) e os nomes dos livros em portugues
(\\toc2 dos arquivos USFM, porbrbsl_usfm.zip) e grava os 66 livros do Antigo e do Novo Testamento
no formato de --text-file dos scripts de treino: um capitulo por documento (documentos separados
por linha em branco) e um versiculo por linha com a referencia inteira na frente, para a
memorizacao poder ser cobrada pela referencia:

    Joao 3:16 Porque Deus amou o mundo de tal maneira que deu o seu Filho unigenito, ...

Os deuterocanonicos e apocrifos que o arquivo tambem traz ficam de fora. A limpeza e minima:
tira as cercas de markdown que vazaram no fim de alguns salmos e o espaco antes da pontuacao
deixado pelas notas removidas.

Com --indice N, cada versiculo tambem vira um documento proprio, fora da ordem do texto: um indice
que so se prediz pela referencia. Um indice numa ordem fixa seria decorado como sequencia (cada
versiculo sairia do anterior, e nao da referencia), entao o par (capitulos na ordem, indice
embaralhado) se repete N vezes, cada indice na sua ordem.

Uso: python tools/preparar_biblia.py -o biblia.txt [--cache DIR] [--indice N [--semente S]]
"""
import argparse
import io
import random
import re
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

URL = "https://ebible.org/Scriptures/{}"
# a VPL usa alguns codigos diferentes dos do USFM
VPL_PARA_USFM = {"SOL": "SNG", "EZE": "EZK", "JOE": "JOL", "NAH": "NAM", "MAR": "MRK", "JOH": "JHN",
                 "PHI": "PHP", "JAM": "JAS", "1JO": "1JN", "2JO": "2JN", "3JO": "3JN"}
ANTIGO = ("GEN EXO LEV NUM DEU JOS JDG RUT 1SA 2SA 1KI 2KI 1CH 2CH EZR NEH EST JOB PSA PRO ECC SNG ISA "
          "JER LAM EZK DAN HOS JOL AMO OBA JON MIC NAM HAB ZEP HAG ZEC MAL").split()
NOVO = ("MAT MRK LUK JHN ACT ROM 1CO 2CO GAL EPH PHP COL 1TH 2TH 1TI 2TI TIT PHM HEB JAS 1PE 2PE 1JN 2JN "
        "3JN JUD REV").split()
VERSICULO = re.compile(r"^(\S+) (\d+):(\d+) (.*)$")


def baixar(nome: str, cache: Path) -> zipfile.ZipFile:
    caminho = cache / nome
    if not caminho.exists():
        cache.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(URL.format(nome), timeout=60) as resposta:
                caminho.write_bytes(resposta.read())
        except urllib.error.URLError as erro:      # o eBible.org pode recusar o urllib (403)
            sys.exit(f"falha ao baixar {URL.format(nome)} ({erro}); baixe-o para {cache} (ex.: curl -O) e rode de novo")
    return zipfile.ZipFile(io.BytesIO(caminho.read_bytes()))


def nomes_dos_livros(usfm: zipfile.ZipFile) -> dict[str, str]:
    nomes = {}
    for arquivo in usfm.namelist():
        if not arquivo.endswith(".usfm"):
            continue
        texto = usfm.read(arquivo).decode("utf-8")
        codigo = re.search(r"^\\id (\S+)", texto, re.M).group(1)
        nome = re.search(r"^\\toc2 (.+?)\s*$", texto, re.M) or re.search(r"^\\h (.+?)\s*$", texto, re.M)
        nomes[codigo] = nome.group(1)
    return nomes


def limpar(texto: str) -> str:
    texto = re.sub(r"\s*```(usfm)?\s*$", "", texto)
    texto = re.sub(r"\s+([,.;:!?])", r"\1", texto)
    return re.sub(r"\s{2,}", " ", texto).strip()


def capitulos(vpl: str, nomes: dict[str, str]) -> list[tuple[str, str]]:
    """(codigo do livro, texto) por capitulo, na ordem do canon; cada linha e 'Livro C:V texto'."""
    por_capitulo: dict[tuple[str, int], list[str]] = {}
    for linha in vpl.splitlines():
        achado = VERSICULO.match(linha)
        if not achado:
            continue
        codigo, capitulo, versiculo, texto = achado.groups()
        codigo = VPL_PARA_USFM.get(codigo, codigo)
        if codigo in ANTIGO or codigo in NOVO:
            por_capitulo.setdefault((codigo, int(capitulo)), []).append(
                f"{nomes[codigo]} {capitulo}:{versiculo} {limpar(texto)}")
    ordem = {codigo: i for i, codigo in enumerate(ANTIGO + NOVO)}
    return [(codigo, "\n".join(versos))
            for (codigo, _), versos in sorted(por_capitulo.items(), key=lambda kv: (ordem[kv[0][0]], kv[0][1]))]


def documentos_com_indice(capitulos: list[str], copias: int, semente: int) -> list[str]:
    """`copias` vezes: os capitulos na ordem e depois cada versiculo como documento proprio, numa
    ordem embaralhada diferente a cada copia. 0 = so os capitulos, sem indice."""
    if copias == 0:
        return list(capitulos)
    versiculos = [linha for capitulo in capitulos for linha in capitulo.split("\n")]
    sorteio, documentos = random.Random(semente), []
    for _ in range(copias):
        indice = versiculos[:]
        sorteio.shuffle(indice)
        documentos += capitulos + indice
    return documentos


def gravar(documentos: list[str], saida: Path) -> None:
    """Formato de --text-file: documentos separados por linha em branco."""
    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.write_text("\n\n".join(documentos) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="preparar_biblia.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("-o", "--output", required=True, help="arquivo de saida (formato de --text-file)")
    parser.add_argument("--cache", default=None, help="pasta para os zips baixados (padrao: a da saida)")
    parser.add_argument("--indice", type=int, default=0,
                        help="copias do par (capitulos, versiculos embaralhados um por documento); 0 = sem indice")
    parser.add_argument("--semente", type=int, default=0, help="semente do embaralhamento do indice")
    args = parser.parse_args(argv)
    if args.indice < 0:
        parser.error("--indice nao pode ser negativo")

    saida = Path(args.output)
    cache = Path(args.cache) if args.cache else saida.parent
    vpl = baixar("porbrbsl_vpl.zip", cache).read("porbrbsl_vpl.txt").decode("utf-8")
    nomes = nomes_dos_livros(baixar("porbrbsl_usfm.zip", cache))
    lista = capitulos(vpl, nomes)
    versiculos = sum(texto.count("\n") + 1 for _, texto in lista)
    documentos = documentos_com_indice([texto for _, texto in lista], args.indice, args.semente)
    gravar(documentos, saida)
    print(f"{len({codigo for codigo, _ in lista})} livros, {len(lista)} capitulos, {versiculos} versiculos, "
          f"{args.indice} copias do indice, {len(documentos)} documentos, {saida.stat().st_size} bytes -> {saida}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
