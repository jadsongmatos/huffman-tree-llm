"""Adaptive (dynamic) Huffman coding: FGK and Vitter Algorithm A.

Both codecs encode a byte stream in a single pass, keeping an evolving
Huffman tree.  The encoder and the decoder rebuild the same tree from the
bit stream alone, so no tree has to be transmitted.

References
----------
FGK
    Faller, Gallager and Knuth, as described by Vitter, "Design and Analysis
    of Dynamic Huffman Codes", JACM 34(4):825-845 (1987), section 2.
Vitter
    Vitter, "Algorithm 673: Dynamic Huffman Coding", ACM TOMS 15(2):158-167
    (1989).  The implementation follows the Pascal code of that paper: a
    "floating tree" with explicit node numbers and blocks of nodes sharing
    weight and leaf/internal kind.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from typing import Iterable

__all__ = [
    "AdaptiveCodec",
    "FGKCodec",
    "VitterCodec",
    "CodecStats",
    "bit_string",
    "bits_to_bytes",
    "bytes_to_bits",
]


@dataclass
class TreeNode:
    """One node of an exported tree."""

    identifier: str
    weight: int
    label: str
    is_leaf: bool
    code: str = ""
    detail: str = ""
    children: list["TreeNode"] = field(default_factory=list)


def _display_byte(value: int) -> str:
    """Human readable label for a byte value."""
    if 32 <= value < 127:
        return chr(value)
    return f"0x{value:02X}"


def _escape_dot(text: str) -> str:
    """Escape a label for use inside an HTML-like Graphviz attribute."""
    return html.escape(text, quote=True)


def _summarize(children: list[TreeNode], limit: int = 12) -> str:
    """Readable summary of the leaves below an internal node.

    Internal nodes carry the bytes they cover, so the tree can be read
    without decoding the identifiers.
    """
    symbols: list[str] = []
    stack = list(children)
    while stack:
        node = stack.pop()
        if node.is_leaf:
            symbols.append("…" if node.label == "O-node" else node.label)
        else:
            stack.extend(node.children)
    symbols.sort(key=lambda item: (item == "…", item))
    if len(symbols) > limit:
        shown = " ".join(symbols[:limit]) + f" +{len(symbols) - limit}"
    else:
        shown = " ".join(symbols)
    return f"[{shown}]"


def tree_to_dot(root: TreeNode, name: str = "huffman") -> str:
    """Render an exported tree as Graphviz DOT (no rendering to PNG)."""
    lines = [
        f"digraph {name} {{",
        '  node [fontname="DejaVu Sans Mono", fontsize="10"];',
        '  edge [fontname="DejaVu Sans Mono", fontsize="9", color="#78909c"];',
    ]

    def walk(node: TreeNode) -> None:
        if node.is_leaf:
            fill, border, font = "#e8f5e9", "#2e7d32", "#1b5e20"
        else:
            fill, border, font = "#fff3e0", "#ef6c00", "#e65100"
        parts = [node.label]
        if node.detail:
            parts.append(node.detail)
        if node.code:
            parts.append(node.code)
        label = "<br/>".join(_escape_dot(part) for part in parts)
        lines.append(
            f"  \"{_escape_dot(node.identifier)}\" [shape=box, style=\"filled,rounded\", "
            f"fillcolor=\"{fill}\", color=\"{border}\", fontcolor=\"{font}\", "
            f"label=\"{label}\"];"
        )
        for child in node.children:
            lines.append(
                f"  \"{_escape_dot(node.identifier)}\" -> "
                f"\"{_escape_dot(child.identifier)}\";"
            )
            walk(child)

    walk(root)
    lines.append("}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# bit helpers
# --------------------------------------------------------------------------

def bit_string(bits: Iterable[int]) -> str:
    """Render a sequence of 0/1 integers as a string."""
    return "".join("1" if b else "0" for b in bits)


def bytes_to_bits(data: bytes) -> str:
    """Expand bytes into their binary representation (most significant bit first)."""
    return "".join(format(b, "08b") for b in data)


def bits_to_bytes(bits: str) -> bytes:
    """Pack a binary string back into bytes; the length must be a multiple of 8."""
    if len(bits) % 8:
        raise ValueError(f"bit string of length {len(bits)} is not byte aligned")
    return bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))


# --------------------------------------------------------------------------
# shared statistics
# --------------------------------------------------------------------------

@dataclass
class CodecStats:
    """Compression figures collected while encoding."""

    algorithm: str
    symbols: int = 0
    distinct_symbols: int = 0
    tree_bits: int = 0
    escape_bits: int = 0
    tree_height: int = 0
    external_path_length: int = 0

    @property
    def total_bits(self) -> int:
        return self.tree_bits + self.escape_bits

    def as_dict(self) -> dict:
        return {
            "algorithm": self.algorithm,
            "symbols": self.symbols,
            "distinct_symbols": self.distinct_symbols,
            "tree_bits": self.tree_bits,
            "escape_bits": self.escape_bits,
            "total_bits": self.total_bits,
            "tree_height": self.tree_height,
            "external_path_length": self.external_path_length,
        }


class AdaptiveCodec:
    """Common interface for the adaptive Huffman codecs."""

    name = "base"

    def encode(self, data: bytes) -> tuple[str, CodecStats]:
        raise NotImplementedError

    def decode(self, bits: str) -> bytes:
        raise NotImplementedError

    # -- reporting ---------------------------------------------------------

    def leaf_codes(self) -> dict[int, str]:
        """Map symbol -> code for every symbol present in the current tree."""
        raise NotImplementedError

    def tree_height(self) -> int:
        raise NotImplementedError

    def external_path_length(self) -> int:
        raise NotImplementedError

    def _finalize(self, stats: CodecStats) -> CodecStats:
        stats.tree_height = self.tree_height()
        stats.external_path_length = self.external_path_length()
        return stats


# --------------------------------------------------------------------------
# FGK
# --------------------------------------------------------------------------

class _FGKNode:
    """A node of the FGK tree.

    Identity comparison is deliberate: the nodes form a cycle through their
    parent links, so structural equality would recurse forever.
    """

    __slots__ = ("weight", "symbol", "is_nyt", "parent", "left", "right")

    def __init__(
        self,
        weight: int,
        symbol: int | None = None,
        is_nyt: bool = False,
        parent: "_FGKNode | None" = None,
        left: "_FGKNode | None" = None,
        right: "_FGKNode | None" = None,
    ) -> None:
        self.weight = weight
        self.symbol = symbol
        self.is_nyt = is_nyt
        self.parent = parent
        self.left = left
        self.right = right

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


class FGKCodec(AdaptiveCodec):
    """Faller-Gallager-Knuth adaptive Huffman coding.

    The tree is kept in the *sibling property* ordering: nodes are listed in
    nondecreasing weight order and each pair of consecutive entries is a
    sibling pair.  ``_nodes[0]`` is therefore the "highest numbered" node of
    the listing (the one whose weight is incremented last), matching the
    numbering used by the original algorithm.
    """

    name = "fgk"

    def __init__(self, alphabet_size: int = 256) -> None:
        self.alphabet_size = alphabet_size
        self._nyt = _FGKNode(weight=0, is_nyt=True)
        self._root = self._nyt
        self._nodes: list[_FGKNode] = []
        self._leaves: dict[int, _FGKNode] = {}

    # -- tree plumbing -----------------------------------------------------

    def _code_for(self, node: _FGKNode) -> str:
        """Path from the root to ``node``; left child is 0, right child is 1."""
        bits: list[str] = []
        current = node
        while current.parent is not None:
            parent = current.parent
            bits.append("0" if parent.left is current else "1")
            current = parent
        return "".join(reversed(bits))

    def _swap(self, first: _FGKNode, second: _FGKNode) -> None:
        """Exchange the positions of two nodes in the tree and in the list.

        Both nodes share a weight and sit at the same level, so each one
        takes over the slot the other one occupied.
        """
        i = self._node_index(first)
        j = self._node_index(second)
        self._nodes[i], self._nodes[j] = self._nodes[j], self._nodes[i]

        first_parent = first.parent
        second_parent = second.parent
        first.parent = second_parent
        second.parent = first_parent

        if first.parent is None:
            self._root = first
        elif first.parent.left is second:
            first.parent.left = first
        else:
            first.parent.right = first

        if second.parent is None:
            self._root = second
        elif second.parent.left is first:
            second.parent.left = second
        else:
            second.parent.right = second


    def _node_index(self, node: _FGKNode) -> int:
        """Position of ``node`` in the listing, compared by identity."""
        for index, candidate in enumerate(self._nodes):
            if candidate is node:
                return index
        raise ValueError("node is not part of the listing")

    def _highest_numbered(self, node: _FGKNode) -> _FGKNode:
        """Last node of the listing that shares ``node``'s weight."""
        weight = node.weight
        for candidate in reversed(self._nodes):
            if candidate.weight == weight:
                return candidate
        return node

    def _insert(self, symbol: int) -> None:
        """Add ``symbol`` to the tree and update the weights along its path.

        The tree is maintained in sibling-property order: ``_nodes`` lists the
        nodes in nondecreasing weight order.  When a node's weight grows it
        may have to be exchanged with the last node of the same weight, which
        is the "highest numbered" node of that weight class.
        """
        leaf = self._leaves.get(symbol)
        if leaf is None:
            spawn = _FGKNode(weight=1, symbol=symbol)
            internal = _FGKNode(
                weight=1,
                parent=self._nyt.parent,
                left=self._nyt,
                right=spawn,
            )
            spawn.parent = internal
            self._nyt.parent = internal

            if internal.parent is not None:
                if internal.parent.left is self._nyt:
                    internal.parent.left = internal
                else:
                    internal.parent.right = internal
            else:
                self._root = internal

            self._nodes.insert(0, internal)
            self._nodes.insert(0, spawn)
            self._leaves[symbol] = spawn
            node = internal.parent
        else:
            node = leaf

        while node is not None:
            highest = self._highest_numbered(node)
            if (
                highest is not node
                and highest.parent is not node
                and node.parent is not highest
            ):
                self._swap(node, highest)
            node.weight += 1
            node = node.parent

    # -- public API --------------------------------------------------------

    def encode(self, data: bytes, step_callback=None) -> tuple[str, CodecStats]:
        """Encode *data*.

        ``step_callback`` (if provided) is called after each symbol is
        processed with ``(codec, symbol, stats)`` so that callers can record
        intermediate snapshots (e.g. for animation).  The callback must **not**
        modify the codec state.
        """
        stats = CodecStats(algorithm=self.name)
        out: list[str] = []
        for byte in data:
            stats.symbols += 1
            leaf = self._leaves.get(byte)
            if leaf is None:
                # The O-node is the whole tree until the first symbol arrives;
                # its code is a single bit, as in the original algorithm.
                code = "0" if self._root is self._nyt else self._code_for(self._nyt)
                out.append(code)
                out.append(format(byte, "08b"))
                stats.escape_bits += 8
            else:
                code = self._code_for(leaf)
                out.append(code)
            stats.tree_bits += len(code)
            self._insert(byte)
            if step_callback:
                step_callback(self, byte, stats)

        stats.distinct_symbols = len(self._leaves)
        return "".join(out), self._finalize(stats)

    def decode(self, bits: str) -> bytes:
        result = bytearray()
        position = 0
        total = len(bits)
        while position < total:
            node = self._root
            while not node.is_leaf:
                if position >= total:
                    raise ValueError("truncated bit stream")
                node = node.right if bits[position] == "1" else node.left
                position += 1

            if node.is_nyt:
                if self._root is self._nyt:
                    # Leading bit of the very first escape.
                    if position >= total:
                        raise ValueError("truncated escape sequence")
                    position += 1
                if position + 8 > total:
                    raise ValueError("truncated escape sequence")
                symbol = int(bits[position:position + 8], 2)
                position += 8
            else:
                symbol = node.symbol
            result.append(symbol)
            self._insert(symbol)
        return bytes(result)


    # -- reporting ---------------------------------------------------------

    def leaf_codes(self) -> dict[int, str]:
        return {symbol: self._code_for(leaf) for symbol, leaf in self._leaves.items()}

    def tree_height(self) -> int:
        def walk(node: _FGKNode) -> int:
            if node.is_leaf:
                return 0
            return 1 + max(walk(node.left), walk(node.right))

        return walk(self._root)

    def external_path_length(self) -> int:
        """Sum of the depths of all leaves, the O-node included.

        This is the ``SUM l(i)`` of the literature: the O-node is a leaf of
        the tree and therefore contributes to the sum.
        """
        total = 0

        def walk(node: _FGKNode, depth: int) -> None:
            nonlocal total
            if node.is_leaf:
                total += depth
                return
            walk(node.left, depth + 1)
            walk(node.right, depth + 1)

        walk(self._root, 0)
        return total

    def export_tree(self) -> TreeNode:
        """Materialise the tree in the common export format."""
        counter = [0]

        def walk(node: _FGKNode) -> TreeNode:
            counter[0] += 1
            identifier = f"n{counter[0]}"
            if node.is_leaf:
                if node.is_nyt:
                    label = "O-node"
                    detail = "símbolos ainda não vistos"
                else:
                    label = _display_byte(node.symbol)
                    detail = ""
                code = self._code_for(node)
                return TreeNode(identifier, node.weight, label, True, code, detail)
            children = [walk(node.left), walk(node.right)]
            return TreeNode(identifier, node.weight, f"Σ {node.weight}", False,
                            detail=_summarize(children),
                            children=children)

        return walk(self._root)


# --------------------------------------------------------------------------
# Vitter Algorithm A (ACM Algorithm 673)
# --------------------------------------------------------------------------

class VitterCodec(AdaptiveCodec):
    """Vitter's Algorithm A, implemented as the floating tree of Algorithm 673.

    Nodes carry *explicit* numbers: leaves are ``1..n`` and internal nodes are
    ``n+1..2n-1``.  Nodes that share a weight and are both leaves or both
    internal form a *block*; blocks are kept in a circular list ordered by
    increasing weight, with the leaf block of a weight preceding its internal
    block.  This ordering is what maintains Vitter's invariant (*), under
    which the tree minimises both the external path length and the height.

    The tree itself is never materialised: parent and child relations are
    recovered from the block metadata, which is what lets a node slide over a
    whole block in constant time.
    """

    name = "vitter"

    def __init__(self, alphabet_size: int = 256) -> None:
        self.n = alphabet_size
        self._initialize()

    # -- initialization ----------------------------------------------------

    def _initialize(self) -> None:
        n = self.n
        self.z = 2 * n - 1
        self.m = 0
        self.e = 0
        self.r = -1

        size = self.z + 1
        self.alpha = [0] * (n + 1)
        self.rep = [0] * (n + 1)
        self.block = [0] * size
        self.weight = [0] * size
        self.parent = [0] * size
        self.parity = [0] * size
        self.rt_child = [0] * size
        self.first = [0] * size
        self.last = [0] * size
        self.prev_block = [0] * size
        self.next_block = [0] * size

        for i in range(1, n + 1):
            self.m += 1
            self.r += 1
            if 2 * self.r == self.m:
                self.e += 1
                self.r = 0
            self.alpha[i] = i
            self.rep[i] = i

        # Block 1 holds the O-node (node n) and is the only block in use.
        self.block[n] = 1
        self.prev_block[1] = 1
        self.next_block[1] = 1
        self.weight[1] = 0
        self.first[1] = n
        self.last[1] = n
        self.parity[1] = 0
        self.parent[1] = 0

        self.avail_block = 2
        for i in range(self.avail_block, self.z):
            self.next_block[i] = i + 1
        self.next_block[self.z] = 0

    # -- block helpers -----------------------------------------------------

    def _new_block(self) -> int:
        b = self.avail_block
        self.avail_block = self.next_block[b]
        return b

    def _free_block(self, b: int) -> None:
        self.next_block[b] = self.avail_block
        self.avail_block = b

    def _find_child(self, node: int, parity: int) -> int:
        """Left (parity 0) or right (parity 1) child of internal ``node``."""
        delta = 2 * (self.first[self.block[node]] - node) + 1 - parity
        right = self.rt_child[self.block[node]]
        gap = right - self.last[self.block[right]]
        if delta <= gap:
            return right - delta
        delta -= gap + 1
        right = self.first[self.prev_block[self.block[right]]]
        gap = right - self.last[self.block[right]]
        if delta <= gap:
            return right - delta
        return self.first[self.prev_block[self.block[right]]] - delta + gap + 1

    def _interchange_leaves(self, first: int, second: int) -> None:
        self.rep[self.alpha[first]] = second
        self.rep[self.alpha[second]] = first
        self.alpha[first], self.alpha[second] = self.alpha[second], self.alpha[first]

    # -- update ------------------------------------------------------------

    def _slide_and_increment(self, q: int) -> int:
        """Increment the weight of ``q`` and return the node to process next.

        ``q`` must be the first node of its block.  The node slides over the
        next block when that would otherwise break invariant (*).
        """
        bq = self.block[q]
        nbq = self.next_block[bq]
        par = self.parent[bq]
        old_parent = par
        old_parity = self.parity[bq]
        slide = False

        if (
            (q <= self.n and self.first[nbq] > self.n and self.weight[nbq] == self.weight[bq])
            or (
                q > self.n
                and self.first[nbq] <= self.n
                and self.weight[nbq] == self.weight[bq] + 1
            )
        ):
            slide = True
            old_parent = self.parent[nbq]
            old_parity = self.parity[nbq]
            if par > 0:
                bpar = self.block[par]
                if self.rt_child[bpar] == q:
                    self.rt_child[bpar] = self.last[nbq]
                elif self.rt_child[bpar] == self.first[nbq]:
                    self.rt_child[bpar] = q
                else:
                    self.rt_child[bpar] += 1
                if par != self.z and self.block[par + 1] != bpar:
                    sibling_block = self.block[par + 1]
                    if self.rt_child[sibling_block] == self.first[nbq]:
                        self.rt_child[sibling_block] = q
                    elif self.block[self.rt_child[sibling_block]] == nbq:
                        self.rt_child[sibling_block] += 1
            self.parent[nbq] = self.parent[nbq] - 1 + self.parity[nbq]
            self.parity[nbq] = 1 - self.parity[nbq]
            nbq = self.next_block[nbq]

        if (
            (
                (q <= self.n and self.first[nbq] <= self.n)
                or (q > self.n and self.first[nbq] > self.n)
            )
            and self.weight[nbq] == self.weight[bq] + 1
        ):
            # Merge q's block into the block of weight one higher.
            self.block[q] = nbq
            self.last[nbq] = q
            if self.last[bq] == q:
                self.next_block[self.prev_block[bq]] = self.next_block[bq]
                self.prev_block[self.next_block[bq]] = self.prev_block[bq]
                self._free_block(bq)
            else:
                if q > self.n:
                    self.rt_child[bq] = self._find_child(q - 1, 1)
                if self.parity[bq] == 0:
                    self.parent[bq] -= 1
                self.parity[bq] = 1 - self.parity[bq]
                self.first[bq] = q - 1
        elif self.last[bq] == q:
            if slide:
                self.prev_block[self.next_block[bq]] = self.prev_block[bq]
                self.next_block[self.prev_block[bq]] = self.next_block[bq]
                self.prev_block[bq] = self.prev_block[nbq]
                self.next_block[bq] = nbq
                self.prev_block[nbq] = bq
                self.next_block[self.prev_block[bq]] = bq
                self.parent[bq] = old_parent
                self.parity[bq] = old_parity
            self.weight[bq] += 1
        else:
            # q becomes the first node of a brand new block.
            b = self._new_block()
            self.block[q] = b
            self.first[b] = q
            self.last[b] = q
            if q > self.n:
                self.rt_child[b] = self.rt_child[bq]
                self.rt_child[bq] = self._find_child(q - 1, 1)
                if self.rt_child[b] == q - 1:
                    self.parent[bq] = q
                elif self.parity[bq] == 0:
                    self.parent[bq] -= 1
            elif self.parity[bq] == 0:
                self.parent[bq] -= 1
            self.first[bq] = q - 1
            self.parity[bq] = 1 - self.parity[bq]
            self.prev_block[b] = self.prev_block[nbq]
            self.next_block[b] = nbq
            self.prev_block[nbq] = b
            self.next_block[self.prev_block[b]] = b
            self.weight[b] = self.weight[bq] + 1
            self.parent[b] = old_parent
            self.parity[b] = old_parity

        return old_parent if q <= self.n else par

    def _update(self, letter: int) -> None:
        """Update the tree after ``letter`` was coded."""
        q = self.rep[letter]
        leaf_to_increment = 0

        if q <= self.m:
            # A zero-weight letter becomes positive.
            self._interchange_leaves(q, self.m)
            if self.r == 0:
                self.r = self.m // 2
                if self.r > 0:
                    self.e -= 1
            self.m -= 1
            self.r -= 1
            q = self.m + 1
            bq = self.block[q]
            if self.m > 0:
                # Split the O-node into an internal node with two children.
                self.block[self.m] = bq
                self.last[bq] = self.m
                old_parent = self.parent[bq]
                self.parent[bq] = self.m + self.n
                self.parity[bq] = 1

                b = self._new_block()
                self.prev_block[b] = bq
                self.next_block[b] = self.next_block[bq]
                self.prev_block[self.next_block[bq]] = b
                self.next_block[bq] = b
                self.parent[b] = old_parent
                self.parity[b] = 0
                self.rt_child[b] = q
                self.block[self.m + self.n] = b
                self.weight[b] = 0
                self.first[b] = self.m + self.n
                self.last[b] = self.m + self.n
                leaf_to_increment = q
                q = self.m + self.n
        else:
            # Interchange q with the leader (first node) of its block.
            self._interchange_leaves(q, self.first[self.block[q]])
            q = self.first[self.block[q]]
            if q == self.m + 1 and self.m > 0:
                leaf_to_increment = q
                q = self.parent[self.block[q]]

        while q > 0:
            q = self._slide_and_increment(q)

        if leaf_to_increment != 0:
            self._slide_and_increment(leaf_to_increment)

    # -- coding ------------------------------------------------------------

    def _encode_letter(self, letter: int) -> tuple[str, int]:
        """Return the code of ``letter`` and the number of escape bits.

        The code of the O-node comes first, followed by the bits that tell
        which unused letter is meant.
        """
        q = self.rep[letter]
        stack: list[int] = []
        escape_bits = 0

        if q <= self.m:
            value = q - 1
            if value < 2 * self.r:
                width = self.e + 1
            else:
                value -= self.r
                width = self.e
            for _ in range(width):
                stack.append(value % 2)
                value //= 2
            escape_bits = width
            q = self.m
            if self.m == self.n:
                # The O-node is still the whole tree; its code is one bit.
                stack.append(0)

        root = self.n if self.m == self.n else self.z
        while q != root:
            block = self.block[q]
            stack.append((self.first[block] - q + self.parity[block]) % 2)
            q = self.parent[block] - (
                self.first[block] - q + 1 - self.parity[block]
            ) // 2

        return "".join("1" if bit else "0" for bit in reversed(stack)), escape_bits

    def _decode_letter(self, bits: str, position: int) -> tuple[int, int]:
        """Decode one letter; returns the letter and the new position."""
        q = self.n if self.m == self.n else self.z
        while q > self.n:
            if position >= len(bits):
                raise ValueError("truncated bit stream")
            q = self._find_child(q, 1 if bits[position] == "1" else 0)
            position += 1

        if q == self.m:
            if self.m == self.n:
                # The O-node was the whole tree; skip its one-bit code.
                if position >= len(bits):
                    raise ValueError("truncated escape sequence")
                position += 1
            value = 0
            for _ in range(self.e):
                if position >= len(bits):
                    raise ValueError("truncated escape sequence")
                value = 2 * value + (1 if bits[position] == "1" else 0)
                position += 1
            if value < self.r:
                if position >= len(bits):
                    raise ValueError("truncated escape sequence")
                value = 2 * value + (1 if bits[position] == "1" else 0)
                position += 1
            else:
                value += self.r
            q = value + 1

        return self.alpha[q], position

    # -- public API --------------------------------------------------------

    def encode(self, data: bytes, step_callback=None) -> tuple[str, CodecStats]:
        """Encode *data*.

        ``step_callback`` (if provided) is called after each symbol is
        processed with ``(codec, symbol, stats)`` so that callers can record
        intermediate snapshots (e.g. for animation).  The callback must **not**
        modify the codec state.
        """
        stats = CodecStats(algorithm=self.name)
        out: list[str] = []
        for byte in data:
            stats.symbols += 1
            letter = byte + 1
            code, escape_bits = self._encode_letter(letter)
            out.append(code)
            stats.tree_bits += len(code) - escape_bits
            stats.escape_bits += escape_bits
            self._update(letter)
            if step_callback:
                step_callback(self, byte, stats)

        stats.distinct_symbols = self.n - self.m
        return "".join(out), self._finalize(stats)

    def decode(self, bits: str) -> bytes:
        result = bytearray()
        position = 0
        while position < len(bits):
            letter, position = self._decode_letter(bits, position)
            result.append(letter - 1)
            self._update(letter)
        return bytes(result)

    # -- reporting ---------------------------------------------------------

    def leaf_codes(self) -> dict[int, str]:
        """Codes of the symbols seen so far, in the current tree."""
        codes: dict[int, str] = {}
        for symbol in sorted(self._seen_symbols()):
            code, _ = self._encode_letter(symbol + 1)
            codes[symbol] = code
        return codes

    def _seen_symbols(self) -> set[int]:
        """Symbols that already have a positive weight leaf."""
        return {
            letter - 1
            for letter in range(1, self.n + 1)
            if self.rep[letter] > self.m
        }

    def tree_height(self) -> int:
        """Height of the tree, in levels below the root."""
        depth: dict[int, int] = {}

        def visit(node: int, level: int) -> None:
            depth[node] = level
            if node <= self.n:
                return
            for parity in (0, 1):
                child = self._find_child(node, parity)
                visit(child, level + 1)

        root = self.n if self.m == self.n else self.z
        visit(root, 0)
        return max(depth.values())

    def external_path_length(self) -> int:
        """Sum of the depths of all leaves, the O-node included.

        This is the ``SUM l(i)`` of the literature: the O-node is a leaf of
        the tree and therefore contributes to the sum.
        """
        total = 0

        def visit(node: int, level: int) -> None:
            nonlocal total
            if node <= self.n:
                total += level
                return
            for parity in (0, 1):
                visit(self._find_child(node, parity), level + 1)

        root = self.n if self.m == self.n else self.z
        visit(root, 0)
        return total

    def _code_of_node(self, node: int) -> str:
        """Path from the root to ``node``; left child is 0, right child is 1."""
        root = self.n if self.m == self.n else self.z
        stack: list[int] = []
        current = node
        while current != root:
            block = self.block[current]
            stack.append((self.first[block] - current + self.parity[block]) % 2)
            current = self.parent[block] - (
                self.first[block] - current + 1 - self.parity[block]
            ) // 2
        return "".join("1" if bit else "0" for bit in reversed(stack))

    def export_tree(self) -> TreeNode:
        """Materialise the floating tree in the common export format."""
        counter = [0]
        codes = self.leaf_codes()

        def walk(node: int) -> TreeNode:
            counter[0] += 1
            identifier = f"n{counter[0]}"
            if node <= self.n:
                if node == self.m:
                    label = "O-node"
                    detail = "símbolos ainda não vistos"
                    code = self._code_of_node(node)
                else:
                    symbol = self.alpha[node] - 1
                    label = _display_byte(symbol)
                    detail = ""
                    code = codes.get(symbol, "")
                return TreeNode(identifier, self._node_weight(node), label, True,
                                code, detail)

            left = walk(self._find_child(node, 0))
            right = walk(self._find_child(node, 1))
            weight = left.weight + right.weight
            return TreeNode(identifier, weight, f"Σ {weight}", False,
                            detail=_summarize([left, right]),
                            children=[left, right])

        root = self.n if self.m == self.n else self.z
        return walk(root)

    def _node_weight(self, node: int) -> int:
        """Weight of a node, read from the block that contains it."""
        return self.weight[self.block[node]]
