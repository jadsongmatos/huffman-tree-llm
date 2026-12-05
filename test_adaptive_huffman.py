"""Tests for the adaptive Huffman codecs.

The bit counts come from the published figures of Hirschberg's "Data
Compression" survey (section 4), which reproduces the FGK and Vitter trees of
the original papers.
"""
import random

import pytest

from adaptive_huffman import FGKCodec, VitterCodec, tree_to_dot

# "aa bbb cccc ddddd eeeeee fffffffgggggggg"
EXAMPLE = "aa bbb cccc ddddd eeeeee fffffffgggggggg"

# "e eae de eabe eae dcf"
ENSEMBLE2 = "e eae de eabe eae dcf"

CODECS = [FGKCodec, VitterCodec]


@pytest.mark.parametrize("codec_cls", CODECS)
def test_round_trip(codec_cls):
    for text in (EXAMPLE, ENSEMBLE2):
        bits, stats = codec_cls().encode(text.encode())
        assert codec_cls().decode(bits) == text.encode()
        assert stats.symbols == len(text)


@pytest.mark.parametrize("codec_cls", CODECS)
def test_round_trip_edge_cases(codec_cls):
    cases = [
        b"",
        b"a",
        b"ab",
        b"aaaa",
        bytes(range(256)),
        bytes(random.Random(7).randrange(256) for _ in range(3000)),
        bytes(random.Random(11).choice(b"abc \n") for _ in range(3000)),
    ]
    for case in cases:
        bits, _ = codec_cls().encode(case)
        assert codec_cls().decode(bits) == case


def test_fgk_matches_published_bit_counts():
    """Hirschberg, Data Compression, section 4: FGK spends 129 and 47 bits."""
    _, stats = FGKCodec().encode(EXAMPLE.encode())
    assert stats.tree_bits == 129

    _, stats = FGKCodec().encode(ENSEMBLE2.encode())
    assert stats.tree_bits == 47


def test_vitter_matches_published_bit_counts():
    """Hirschberg, Data Compression, section 4: Vitter spends 124 and 47 bits."""
    _, stats = VitterCodec().encode(EXAMPLE.encode())
    assert stats.tree_bits == 124

    _, stats = VitterCodec().encode(ENSEMBLE2.encode())
    assert stats.tree_bits == 47


def test_fgk_code_of_second_c():
    """Figure 4.1: FGK transmits 1101 for the second 'c' of EXAMPLE."""
    codec = FGKCodec()
    seen = 0
    code = None
    for char in EXAMPLE:
        leaf = codec._leaves.get(ord(char))
        current = codec._code_for(leaf) if leaf else codec._code_for(codec._nyt)
        if char == "c":
            seen += 1
            if seen == 2:
                code = current
        codec._insert(ord(char))
    assert code == "1101"


def test_vitter_code_of_second_c():
    """Figure 4.5: Vitter transmits 001 for the second 'c' of EXAMPLE."""
    codec = VitterCodec()
    seen = 0
    code = None
    for char in EXAMPLE:
        current, _ = codec._encode_letter(ord(char) + 1)
        if char == "c":
            seen += 1
            if seen == 2:
                code = current
        codec._update(ord(char) + 1)
    assert code == "001"


def test_tree_metrics_after_prefix():
    """Hirschberg, section 4: Vitter has height 3/EPL 12, FGK height 4/EPL 14."""
    prefix = "aa bbb c"

    fgk = FGKCodec()
    for char in prefix:
        fgk._insert(ord(char))
    assert fgk.tree_height() == 4
    assert fgk.external_path_length() == 14

    vitter = VitterCodec()
    for char in prefix:
        vitter._update(ord(char) + 1)
    assert vitter.tree_height() == 3
    assert vitter.external_path_length() == 12


@pytest.mark.parametrize("codec_cls", CODECS)
def test_codes_are_prefix_free(codec_cls):
    codec = codec_cls()
    codec.encode(EXAMPLE.encode())
    codes = sorted(codec.leaf_codes().values())
    for index, shorter in enumerate(codes):
        for longer in codes[index + 1:]:
            assert not longer.startswith(shorter)


@pytest.mark.parametrize("codec_cls", CODECS)
def test_tree_weights_match_input(codec_cls):
    codec = codec_cls()
    _, stats = codec.encode(EXAMPLE.encode())
    tree = codec.export_tree()

    total = 0
    nodes = [tree]
    while nodes:
        node = nodes.pop()
        if node.is_leaf:
            total += node.weight
        else:
            nodes.extend(node.children)
    assert total == stats.symbols


@pytest.mark.parametrize("codec_cls", CODECS)
def test_dot_export_is_well_formed(codec_cls):
    codec = codec_cls()
    codec.encode(EXAMPLE.encode())
    dot = tree_to_dot(codec.export_tree(), "test")
    assert dot.startswith("digraph test {")
    assert dot.rstrip().endswith("}")
    assert dot.count("{") == dot.count("}")
