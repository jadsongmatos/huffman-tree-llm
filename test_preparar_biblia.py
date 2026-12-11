"""Tests for tools/preparar_biblia.py: the reference index appended after the chapters."""
import importlib.util
from argparse import Namespace
from pathlib import Path

import finetune_smol_tree as ft

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("preparar_biblia", ROOT / "tools" / "preparar_biblia.py")
pb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pb)

CHAPTERS = ["\n".join(f"Livro {c}:{v} texto {c}.{v}" for v in range(1, 21)) for c in range(1, 4)]
VERSES = [line for chapter in CHAPTERS for line in chapter.split("\n")]
PER_COPY = len(CHAPTERS) + len(VERSES)


def index_of(docs, copy):
    return docs[copy * PER_COPY + len(CHAPTERS):(copy + 1) * PER_COPY]


def test_each_copy_has_the_chapters_in_order_then_every_verse_once_as_its_own_document():
    docs = pb.documentos_com_indice(CHAPTERS, copias=3, semente=0)

    assert len(docs) == 3 * PER_COPY
    for copy in range(3):
        assert docs[copy * PER_COPY:copy * PER_COPY + len(CHAPTERS)] == CHAPTERS
        assert sorted(index_of(docs, copy)) == sorted(VERSES)


def test_every_copy_of_the_index_has_its_own_order_and_the_seed_fixes_them():
    docs = pb.documentos_com_indice(CHAPTERS, copias=3, semente=0)
    orders = [index_of(docs, copy) for copy in range(3)]

    assert len({tuple(order) for order in orders}) == 3          # um indice fixo seria decorado como sequencia
    assert all(order != VERSES for order in orders)
    assert pb.documentos_com_indice(CHAPTERS, copias=3, semente=0) == docs
    assert pb.documentos_com_indice(CHAPTERS, copias=3, semente=1) != docs


def test_zero_copies_is_the_plain_corpus():
    assert pb.documentos_com_indice(CHAPTERS, copias=0, semente=0) == CHAPTERS


def test_the_written_file_reads_back_as_the_same_documents(tmp_path):
    docs = pb.documentos_com_indice(CHAPTERS, copias=2, semente=0)
    path = tmp_path / "biblia.txt"
    pb.gravar(docs, path)

    assert ft.load_texts(Namespace(text_file=str(path), max_chars=0, max_docs=0)) == docs
