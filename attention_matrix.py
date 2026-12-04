#!/usr/bin/env python3
"""
attention_matrix - matriz de atencao completa do LLM em arvore de Huffman, todas as camadas somadas.

Para uma sequencia (entradas x_0..x_{T-1}, alvos x_1..x_T, teacher forcing) pega a mascara de
atencao de CADA camada do codigo real do modelo (tree_lm.TreeLM.attention_mask; a variante
`smol` usa smol_tree.TreeRunner.attention_masks, que deixa a posicao 0 sempre visivel), soma
sobre as camadas e desenha a matriz T x T. A cor da celula (consulta t, chave s) e o numero de
camadas cuja mascara deixa t ler s: escuro = poucas camadas, claro = muitas.

Regra (testada contra um oraculo so com strings): contagem = 1 + bits em comum entre o codigo de
Huffman do token ALVO (linha) e o do token da CHAVE (coluna); a profundidade D se for o mesmo
token; 0 acima da diagonal (futuro, mascara causal).

Painel A: a arvore do PNG (Genesis 1:1, D = 4), com as quatro mascaras e a soma anotada.
Painel B: escala realista, arvore de Huffman das frequencias de um corpus de palavras e uma
janela real de T palavras. Sem corpus informado usa o manual de referencia do Python (stdlib,
offline).

Com --tree o painel B usa a arvore REAL: o tree.json que o build_tree.py gravou com o tokenizador
do modelo (SmolLM3) e o corpus do treino (FineWeb2-HQ). A janela de T+1 tokens vem de um texto
tokenizado com o tokenizador registrado na arvore (--text-file; --tokenizer troca) ou de IDs ja
prontos (--ids); --start escolhe o primeiro token. V e D saem da arvore, nao do tokenizador.

Uso:
  attention_matrix.py [-o SAIDA.png] [--text-file ARQUIVO] [-t T] [--variant tree|smol]
  attention_matrix.py --tree ARVORE.json (--text-file TEXTO | --ids IDS) [--tokenizer NOME]
                      [--start N] [-t T] [-o SAIDA.png] [--variant tree|smol]

stdout: o caminho absoluto do PNG. stderr: o relatorio. Saidas: 0 ok, 1 erro, 2 uso invalido.
"""
import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from matplotlib import font_manager
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

import build_tree
import smol_tree
import token_partition
import tree_lm

PROG = "attention_matrix.py"
VARIANTS = ("tree", "smol")

# --- paleta (rampa azul sequencial documentada; escuro = poucas camadas) -----------------
SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
FUTURE = "#efefef"     # ponto medio neutro: celula que nenhuma camada le (futuro, ou nao lida na camada)
READ = "#f47230"       # laranja (2o contexto sequencial): "esta camada le", so nas miniaturas
TEXT_ON_DARK = "#ffffff"
TEXT_ON_LIGHT = "#0b0b0b"
# degraus 700 -> 250 da rampa azul: o extremo claro ainda passa de 2:1 contra a superficie
BLUE_RAMP = ["#0e3d7e", "#0f4a96", "#1757ac", "#1b64be", "#2370cd",
             "#257de0", "#338ced", "#519ced", "#6aabf1", "#84b9f3"]

# --- a arvore do PNG: Genesis 1:1 em 11 tokens, IDs na ordem de primeira ocorrencia ------------
PNG_TOKENS = ["No", "·princípio", "·Deus", "·cri", "ou", "·os", "·cé", "us", "·e", "·a", "·terra"]
PNG_CODES = ["1010", "1011", "1100", "1101", "1110", "1111", "000", "001", "010", "011", "100"]


# --- mascaras e contagem (codigo real do modelo) ---------------------------------------------

def layer_masks(codes: list[str], tokens: list[int], targets: list[int],
                variant: str = "tree") -> torch.Tensor:
    """(D, T, T) bool: a mascara de cada camada com teacher forcing, pelo codigo do proprio modelo.

    `tree`: tree_lm.TreeLM.attention_mask (desenho puro; linha sem chave e absorvida pelo sink
    aprendido, que nao e uma coluna). `smol`: smol_tree.TreeRunner.attention_masks (SmolLM3; a
    posicao 0 fica sempre visivel)."""
    if variant not in VARIANTS:
        raise ValueError(f"variante desconhecida: {variant} (use {' ou '.join(VARIANTS)})")
    if not tokens or len(tokens) != len(targets):
        raise ValueError("entradas e alvos precisam ter o mesmo comprimento, ao menos 1")
    spec = tree_lm.TreeSpec(codes)
    x = torch.tensor([tokens])
    y = torch.tensor([targets])
    with torch.no_grad():
        if variant == "tree":
            model = tree_lm.TreeLM(spec, d_model=8, n_heads=2)
            masks = [model.attention_mask(x, y, layer)[0] for layer in range(1, spec.layers + 1)]
        else:
            runner = smol_tree.TreeRunner(spec, spec.layers, 8, 1e-6, True, "even", torch.ones(8))
            masks = [mask[0] for mask in runner.attention_masks(x, y)]
    return torch.stack(masks)


def combined_count(masks: torch.Tensor) -> torch.Tensor:
    """(T, T) int: em quantas camadas a consulta t le a chave s."""
    return masks.long().sum(0)


def attended_fraction(count: torch.Tensor, depth: int) -> float:
    """Parte das celulas da atencao causal densa (D camadas x T(T+1)/2) que as mascaras mantem."""
    length = count.shape[0]
    return count.sum().item() / (depth * length * (length + 1) / 2)


# --- cores ------------------------------------------------------------------------------------

def _hex_to_rgb(color: str) -> tuple[float, float, float]:
    return tuple(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))


def _rgb_to_hex(rgb) -> str:
    return "#" + "".join(f"{round(min(max(c, 0.0), 1.0) * 255):02x}" for c in rgb)


def _linear(channel: float) -> float:
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


def _to_oklab(color: str) -> tuple[float, float, float]:
    r, g, b = (_linear(c) for c in _hex_to_rgb(color))
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l, m, s = (math.copysign(abs(v) ** (1 / 3), v) for v in (l, m, s))
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def _from_oklab(lab: tuple[float, float, float]) -> str:
    lightness, a, b = lab
    l = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (lightness - 0.0894841775 * a - 1.2914855480 * b) ** 3
    linear = (4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
              -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
              -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s)
    encode = lambda c: 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
    return _rgb_to_hex(encode(max(c, 0.0)) for c in linear)


def ramp_position(count: int, depth: int) -> float:
    """Posicao (0 = escuro, 1 = claro) da contagem `count` na rampa de `depth` niveis.

    Escala logaritmica: a mesma razao de camadas da o mesmo passo de cor. A contagem e muito
    assimetrica (num texto real metade das celulas tem 1 camada e 83% tem 3 ou menos), e numa
    rampa linear quase todas ficariam no mesmo azul-escuro."""
    return math.log(count) / math.log(depth)


def ramp_colors(levels: int) -> list[str]:
    """`levels` cores, a primeira (1 camada) a mais escura e a ultima (D camadas) a mais clara.

    Espacadas por `ramp_position` ao longo dos degraus documentados da rampa azul (700 -> 250):
    cai exatamente em um degrau quando a posicao e inteira e interpola em OKLab entre degraus
    vizinhos nos demais casos."""
    if levels < 1:
        raise ValueError("o numero de niveis deve ser >= 1")
    if levels == 1:
        return [BLUE_RAMP[-1]]
    last = len(BLUE_RAMP) - 1
    colors = []
    for index in range(levels):
        position = ramp_position(index + 1, levels) * last
        low = min(int(position), last)
        fraction = position - low
        if fraction < 1e-9 or low == last:
            colors.append(BLUE_RAMP[low])
        else:
            start, end = _to_oklab(BLUE_RAMP[low]), _to_oklab(BLUE_RAMP[low + 1])
            colors.append(_from_oklab(tuple(a + (b - a) * fraction for a, b in zip(start, end))))
    return colors


def _luminance(color: str) -> float:
    r, g, b = (_linear(c) for c in _hex_to_rgb(color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(a: str, b: str) -> float:
    high, low = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def text_color(background: str) -> str:
    """Tinta do numero dentro da celula: a de maior contraste contra o fundo."""
    return max((TEXT_ON_DARK, TEXT_ON_LIGHT), key=lambda ink: _contrast(ink, background))


# --- casos: sequencia + arvore + mascaras --------------------------------------------------------

@dataclass(eq=False)
class Case:
    codes: list[str]
    tokens: list[int]            # entradas x_0..x_{T-1}
    targets: list[int]           # alvos x_1..x_T
    vocab: list[str]             # texto de cada ID
    variant: str
    masks: torch.Tensor          # (D, T, T) bool
    count: torch.Tensor          # (T, T) int
    source: str = ""
    corpus_tokens: int = 0
    window_start: int = 0
    unit: str = "palavras"       # o que e um "token" do vocabulario no texto da figura
    window_source: str = ""      # de onde veio a janela ("" = do proprio corpus da arvore)
    tokenizer: str = ""          # tokenizador da arvore real, se houver

    @property
    def depth(self) -> int:
        return self.masks.shape[0]


def make_case(codes, tokens, targets, vocab, variant="tree", **extra) -> Case:
    masks = layer_masks(codes, tokens, targets, variant)
    return Case(codes, tokens, targets, vocab, variant, masks, combined_count(masks), **extra)


def genesis_case(variant: str = "tree") -> Case:
    """Painel A: o exemplo do PNG, tokens 0..9 como entrada e 1..10 como alvo."""
    return make_case(PNG_CODES, list(range(10)), list(range(1, 11)), PNG_TOKENS, variant,
                     source="Genesis 1:1 (arvore do PNG)")


WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")


def word_tokens(text: str) -> list[str]:
    """Palavras, numeros e pontuacao, em minusculas (tokenizacao simples e reproduzivel)."""
    return re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?|\d+|[^\w\s]", text.lower())


def pick_window(words: list[str], length: int, min_words: float = 0.9) -> int:
    """Primeiro indice cuja janela de `length` tokens e prosa (>= min_words de palavras)."""
    flags = [bool(WORD.fullmatch(word)) for word in words]
    run = sum(flags[:length])
    for start in range(len(words) - length + 1):
        if start:
            run += flags[start + length - 1] - flags[start - 1]
        if run >= min_words * length:
            return start
    raise ValueError(f"nenhuma janela de {length} tokens de prosa no corpus")


def words_case(text: str, length: int, variant: str = "tree", source: str = "") -> Case:
    """Painel B: arvore de Huffman das frequencias de palavras de `text` (ID 0 = a mais
    frequente) e uma janela real de `length` entradas + 1 alvo final."""
    words = word_tokens(text)
    if len(words) < length + 1:
        raise ValueError(f"o corpus tem {len(words)} tokens; sao necessarios ao menos {length + 1}")
    counts = Counter(words)
    first_seen = {}
    for index, word in enumerate(words):
        first_seen.setdefault(word, index)
    vocab = sorted(counts, key=lambda word: (-counts[word], first_seen[word]))
    identifier = {word: index for index, word in enumerate(vocab)}
    codes = token_partition.huffman_codes([counts[word] for word in vocab])
    start = pick_window(words, length + 1)
    ids = [identifier[word] for word in words[start:start + length + 1]]
    return make_case(codes, ids[:-1], ids[1:], vocab, variant,
                     source=source, corpus_tokens=len(words), window_start=start)


# --- arvore real: o tree.json do build_tree.py e uma janela de IDs -----------------------------------

def read_ids(text: str) -> list[int]:
    """IDs de um arquivo: lista JSON ([1, 2, 3]) ou numeros separados por espaco, virgula ou quebra de linha."""
    stripped = text.strip()
    if stripped.startswith("["):
        try:
            values = json.loads(stripped)
        except json.JSONDecodeError as error:
            raise ValueError(f"lista de IDs invalida: {error}") from None
        if not all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in values):
            raise ValueError("a lista de IDs so pode ter inteiros >= 0")
    else:
        pieces = [piece for piece in re.split(r"[\s,]+", stripped) if piece]
        for piece in pieces:
            if not piece.isascii() or not piece.isdigit():
                raise ValueError(f"ID invalido: {piece!r}")
        values = [int(piece) for piece in pieces]
    if not values:
        raise ValueError("nenhum ID no arquivo")
    return values


def window(ids: list[int], length: int, start: int = 0) -> list[int]:
    """Os length + 1 IDs a partir de `start`: `length` entradas e o alvo final."""
    if start < 0 or start + length + 1 > len(ids):
        raise ValueError(f"a janela de {length + 1} tokens a partir do token {start} nao cabe: "
                         f"o texto tem {len(ids)} tokens")
    return ids[start:start + length + 1]


def encode_text(tokenizer, text: str) -> list[int]:
    """IDs do trecho como o build_tree conta o corpus (sem tokens especiais); sem EOS, pois nao e um documento."""
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def load_tokenizer(name: str):
    """Tokenizador do Hugging Face (nome do repositorio ou pasta local); o import so acontece aqui."""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        raise ValueError("o pacote transformers nao esta instalado: instale-o ou passe --ids com os IDs da janela") from None
    return AutoTokenizer.from_pretrained(name)


def tree_case(tree: dict, ids: list[int], variant: str = "tree", window_start: int = 0,
              window_source: str = "") -> Case:
    """Painel B com a arvore gravada pelo build_tree.py e uma janela de IDs (entradas ids[:-1], alvos ids[1:]).

    Sem o tokenizador o "texto" de cada ID e o proprio numero."""
    codes = tree["codes"]
    outside = [identifier for identifier in ids if not 0 <= identifier < len(codes)]
    if outside:
        raise ValueError(f"o ID {outside[0]} esta fora do vocabulario da arvore (0 a {len(codes) - 1})")
    corpus_tokens = tree["tokens"] if "tokens" in tree else sum(tree["counts"])
    return make_case(codes, ids[:-1], ids[1:], [str(identifier) for identifier in range(len(codes))], variant,
                     source=tree.get("source", ""), corpus_tokens=corpus_tokens, window_start=window_start,
                     unit="tokens", window_source=window_source, tokenizer=tree.get("tokenizer", ""))


def summary(case: Case) -> dict:
    length = len(case.tokens)
    lower = torch.tril(torch.ones(length, length, dtype=torch.bool))
    values = case.count[lower]
    return {
        "cells": int(lower.sum()),
        "mean_layers": values.float().mean().item(),
        "fraction": attended_fraction(case.count, case.depth),
        "full_share": (values == case.depth).float().mean().item(),
        "single_share": (values == 1).float().mean().item(),
    }


# --- a imagem ----------------------------------------------------------------------------------------

DPI = 100
WIDTH = 1800
MARGIN = 72


def _available(names: list[str], installed: set[str] | None = None) -> list[str]:
    """So as familias instaladas: o matplotlib avisa uma vez por texto de cada familia ausente da lista."""
    if installed is None:
        installed = {font.name for font in font_manager.fontManager.ttflist}
    return [name for name in names if name in installed] or ["DejaVu Sans"]     # a DejaVu vem com o matplotlib


FONT = _available(["Inter", "DejaVu Sans"])
FONT_SEMIBOLD = _available(["Inter SemiBold", "Inter", "DejaVu Sans"])
FONT_MONO = ["DejaVu Sans Mono"]


def _pt(px: float) -> float:
    return px * 72 / DPI


def _pt_number(value: float, decimals: int = 1) -> str:
    return f"{value:.{decimals}f}".replace(".", ",")


def _pt_integer(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _pt_percent(share: float) -> str:
    """Porcentagem com uma casa abaixo de 10% (0,4% nao vira 0%) e inteira a partir dai."""
    value = 100 * share
    return f"{_pt_number(value, 1 if round(value, 1) < 10 else 0)}%"


class _Canvas:
    """Coordenadas em pixels (origem no canto superior esquerdo) sobre uma Figure sem pyplot."""

    def __init__(self, height: int):
        self.width, self.height = WIDTH, height
        self.fig = Figure(figsize=(WIDTH / DPI, height / DPI), dpi=DPI, facecolor=SURFACE)

    def axes(self, x, y, w, h):
        ax = self.fig.add_axes([x / self.width, 1 - (y + h) / self.height, w / self.width, h / self.height])
        ax.set_axis_off()
        return ax

    def text(self, x, y, string, size, color=INK, family=FONT, weight="normal", ha="left", va="top",
             rotation=0):
        return self.fig.text(x / self.width, 1 - y / self.height, string, fontsize=_pt(size), color=color,
                             fontfamily=family, fontweight=weight, ha=ha, va=va, rotation=rotation)

    def rect(self, x, y, w, h, color):
        self.fig.add_artist(Rectangle((x / self.width, 1 - (y + h) / self.height), w / self.width,
                                      h / self.height, transform=self.fig.transFigure,
                                      facecolor=color, edgecolor="none"))


def _draw_cells(ax, values: np.ndarray, palette: list[str], gap_px: float) -> None:
    """Uma celula por entrada de `values` (indice na paleta); o vao de superficie entre elas."""
    n = values.shape[0]
    cmap = ListedColormap(palette)
    norm = BoundaryNorm(np.arange(-0.5, len(palette) + 0.5), cmap.N)
    ax.pcolormesh(np.arange(n + 1), np.arange(n + 1), values, cmap=cmap, norm=norm,
                  edgecolors=SURFACE, linewidth=_pt(gap_px))
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)


def _count_values(case: Case) -> np.ndarray:
    return case.count.numpy()


def _legend(canvas: _Canvas, y: float, depth: int) -> float:
    """Rampa de 1 a D, extremos nomeados e o swatch do futuro; devolve o y logo abaixo."""
    colors = ramp_colors(depth)
    swatch = min(120, 720 // depth)
    total = swatch * depth
    x0 = (WIDTH - total) / 2
    height = 44
    labelled = set(range(depth)) if depth <= 8 else {0, depth - 1} | set(range(0, depth - 2, 4))
    for index, color in enumerate(colors):
        canvas.rect(x0 + index * swatch, y, swatch - (2 if swatch > 20 else 0), height, color)
        if index in labelled:
            canvas.text(x0 + index * swatch + swatch / 2, y + height + 10, str(index + 1), 26,
                        color=INK_SECONDARY, ha="center")
    canvas.text(x0 - 24, y + height / 2, "poucas camadas", 28, color=INK, ha="right", va="center")
    canvas.text(x0 + total + 24, y + height / 2, "muitas camadas", 28, color=INK, ha="left", va="center")
    caption = y + height + 62                      # o "futuro" fica na linha da legenda, longe das pontas da rampa
    canvas.text(WIDTH / 2, caption, "nº de camadas que leem a célula (cor em escala log: mesma razão, mesmo passo)",
                26, color=INK_SECONDARY, ha="center")
    canvas.rect(MARGIN, caption - 2, 32, 32, FUTURE)
    canvas.text(MARGIN + 32 + 14, caption + 14, "futuro (s > t)", 26, color=INK_SECONDARY, va="center")
    return caption + 90


def _panel_a(canvas: _Canvas, case: Case, y: float, axes: dict) -> float:
    length, depth = len(case.tokens), case.depth
    canvas.text(MARGIN, y, f"A · Seu exemplo: Gênesis 1:1, {len(case.vocab)} tokens, D = {depth} camadas", 40,
                family=FONT_SEMIBOLD)
    y += 62
    canvas.text(MARGIN, y, "Cada camada só deixa a posição t ler as chaves do caminho já decidido (laranja).", 30,
                color=INK_SECONDARY)
    canvas.text(MARGIN, y + 42, f"Somando as {depth} máscaras, camada por camada, sai a matriz grande abaixo.", 30,
                color=INK_SECONDARY)
    y += 42 + 42 + 36

    mini = min(330, int((WIDTH - 2 * MARGIN - (depth - 1) * 60) / depth))
    gap = (WIDTH - 2 * MARGIN - depth * mini) / max(depth - 1, 1)
    axes["layers"] = []
    for layer in range(depth):
        x = MARGIN + layer * (mini + gap)
        decided = layer
        canvas.text(x + mini / 2, y, f"camada {layer + 1}", 34, ha="center",
                    family=FONT_SEMIBOLD)
        canvas.text(x + mini / 2, y + 42, "raiz: lê tudo" if decided == 0 else
                    f"{decided} bit{'s' if decided > 1 else ''} decidido{'s' if decided > 1 else ''}", 26,
                    color=INK_SECONDARY, ha="center")
        ax = canvas.axes(x, y + 92, mini, mini)
        _draw_cells(ax, case.masks[layer].int().numpy(), [FUTURE, READ], gap_px=3)
        axes["layers"].append(ax)
    y += 92 + mini + 50

    cell = 1080 // length
    size = cell * length
    left_labels = 430
    x0 = (WIDTH - (left_labels + size)) / 2 + left_labels
    header = 292
    top = y + header
    code_width = 4 * 16
    canvas.text(x0 + size / 2, y, "coluna s: token lido x$_s$ e seu código", 30, ha="center",
                family=FONT_SEMIBOLD)
    canvas.text(x0 - 16, top - 90, "linha t: lê x$_t$", 30, ha="right", family=FONT_SEMIBOLD)
    canvas.text(x0 - 16, top - 50, "e prevê x$_{t{+}1}$ (código do alvo)", 28, ha="right", color=INK_SECONDARY)
    for s in range(length):
        cx = x0 + (s + 0.5) * cell
        canvas.text(cx, top - 14, case.codes[case.tokens[s]], 26, family=FONT_MONO, color=INK_SECONDARY,
                    rotation=90, ha="center", va="bottom")
        canvas.text(cx, top - 14 - code_width - 22, case.vocab[case.tokens[s]], 30, rotation=90, ha="center",
                    va="bottom")
    for t in range(length):
        cy = top + (t + 0.5) * cell
        canvas.text(x0 - 16, cy, case.codes[case.targets[t]], 26, family=FONT_MONO, color=INK_SECONDARY,
                    ha="right", va="center")
        canvas.text(x0 - 16 - code_width - 26, cy, f"{case.vocab[case.tokens[t]]} → {case.vocab[case.targets[t]]}",
                    30, ha="right", va="center")

    ax = canvas.axes(x0, top, size, size)
    palette = [FUTURE] + ramp_colors(depth)
    _draw_cells(ax, _count_values(case), palette, gap_px=6)
    for t in range(length):
        for s in range(t + 1):
            value = int(case.count[t, s])
            ax.text(s + 0.5, t + 0.5, str(value), ha="center", va="center", fontsize=_pt(38),
                    fontfamily=FONT_SEMIBOLD, color=text_color(palette[value]))
    axes["genesis"] = ax
    y = top + size + 64
    y = _legend(canvas, y, depth)
    canvas.text(MARGIN, y, "Regra: nº de camadas = 1 + bits em comum entre o código do token alvo (linha) e o do", 28,
                color=INK_SECONDARY)
    canvas.text(MARGIN, y + 40, "token da chave (coluna); D quando é o mesmo token. Acima da diagonal: futuro.", 28,
                color=INK_SECONDARY)
    return y + 40 + 40


def _ticks(length: int) -> list[int]:
    step = 1 if length <= 12 else 2 if length <= 24 else 4 if length <= 40 else 8
    return list(range(0, length, step))


def _shorten(text: str, limit: int = 32) -> str:
    """Nome longo (repositorio, caminho) no cabecalho: o comeco e o fim, com reticencias no meio."""
    if len(text) <= limit:
        return text
    head = (limit - 1) // 2
    return text[:head] + "…" + text[-(limit - 1 - head):]


def _scale_lines(case: Case) -> list[str]:
    """Linhas de apoio do painel B: de onde vem a arvore, o tokenizador (se houver) e a sequencia."""
    lines = [f"Árvore de Huffman das frequências de {_pt_integer(case.corpus_tokens)} tokens "
             f"({_shorten(case.source) or 'corpus'})."]
    if case.tokenizer:
        lines.append(f"Tokenizador {_shorten(case.tokenizer)}.")
    origin = f"de {_shorten(case.window_source)}" if case.window_source else "desse mesmo corpus"
    lines.append(f"Sequência: trecho real de {len(case.tokens) + 1} {case.unit} {origin}.")
    return lines


def _panel_b(canvas: _Canvas, case: Case, y: float, axes: dict) -> float:
    length, depth = len(case.tokens), case.depth
    stats = summary(case)
    canvas.text(MARGIN, y, f"B · Escala realista: V = {_pt_integer(len(case.vocab))} {case.unit}, D = {depth} camadas, "
                f"T = {length}", 40, family=FONT_SEMIBOLD)
    y += 62
    lines = _scale_lines(case)
    for number, line in enumerate(lines):
        canvas.text(MARGIN, y + 42 * number, line, 30, color=INK_SECONDARY)
    y += 42 * len(lines) + 40

    size = 1200
    x0 = (WIDTH - size) / 2
    ax = canvas.axes(x0, y, size, size)
    palette = [FUTURE] + ramp_colors(depth)
    _draw_cells(ax, _count_values(case), palette, gap_px=1.5)
    axes["scale"] = ax
    if length >= 32:                              # o triangulo do futuro, vazio, serve de legenda de leitura
        ax.text(0.40 * length, 1.2, "Mais claro: a chave é o mesmo token que a\nlinha vai prever (ou vizinho na "
                "árvore).\nMais escuro: pouco em comum com o alvo.", ha="left", va="top", fontsize=_pt(26),
                fontfamily=FONT, color=INK_SECONDARY, linespacing=1.45)
    cell = size / length
    for position in _ticks(length):
        canvas.text(x0 + (position + 0.5) * cell, y + size + 12, str(position), 24, color=INK_SECONDARY, ha="center")
        canvas.text(x0 - 14, y + (position + 0.5) * cell, str(position), 24, color=INK_SECONDARY, ha="right",
                    va="center")
    canvas.text(x0 + size / 2, y + size + 52, "coluna s: posição lida", 28, ha="center")
    canvas.text(x0 - 80, y + size / 2, "linha t: posição que prevê o próximo token", 28, ha="center", va="bottom",
                rotation=90)
    y += size + 52 + 56
    y = _legend(canvas, y, depth)
    canvas.text(MARGIN, y, f"Cada célula é lida, em média, por {_pt_number(stats['mean_layers'])} das {depth} camadas: "
                f"{_pt_number(100 * stats['fraction'])}% da atenção causal densa.", 28, color=INK_SECONDARY)
    canvas.text(MARGIN, y + 40, f"{_pt_percent(stats['single_share'])} das células só a camada raiz lê; "
                f"{_pt_percent(stats['full_share'])} são lidas pelas {depth} camadas.", 28,
                color=INK_SECONDARY)
    if case.variant == "smol":
        note = "Versão SmolLM3: a posição 0 (sink) fica visível em toda camada, então a coluna 0 é a mais clara."
    else:
        note = "Desenho puro: sem sink. Na versão SmolLM3 a posição 0 fica visível em toda camada (coluna 0 mais clara)."
    canvas.text(MARGIN, y + 80, note, 28, color=INK_SECONDARY)
    return y + 80 + 40


def _draw(canvas: _Canvas, genesis: Case, scale: Case) -> tuple[dict, float]:
    axes: dict = {}
    y = 60
    canvas.text(MARGIN, y, "Matriz de atenção completa", 60, family=FONT_SEMIBOLD)
    y += 86
    canvas.text(MARGIN, y, "Cada célula (linha t, coluna s) conta em quantas das D camadas a máscara deixa a", 30,
                color=INK_SECONDARY)
    canvas.text(MARGIN, y + 42, "posição t ler a posição s, com todas as camadas somadas.", 30, color=INK_SECONDARY)
    canvas.text(MARGIN, y + 94, "Escuro: poucas camadas  ·  Claro: muitas camadas", 32, family=FONT_SEMIBOLD)
    y += 94 + 40 + 56
    y = _panel_a(canvas, genesis, y, axes)
    y += 80
    y = _panel_b(canvas, scale, y, axes)
    return axes, y


def build_figure(genesis: Case, scale: Case):
    """(Figure, eixos): painel A (as D mascaras e a soma anotada) e painel B (escala realista).

    Duas passadas: a primeira so mede a altura do conteudo; a segunda desenha na figura final."""
    _, end = _draw(_Canvas(12000), genesis, scale)
    canvas = _Canvas(int(end + MARGIN))
    axes, _ = _draw(canvas, genesis, scale)
    return canvas.fig, axes


# --- CLI ------------------------------------------------------------------------------------------------

def _length(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"T invalido: {value!r}") from None
    if number < 2:
        raise argparse.ArgumentTypeError("T deve ser >= 2")
    return number


def _start(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--start invalido: {value!r}") from None
    if number < 0:
        raise argparse.ArgumentTypeError("--start deve ser >= 0")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", default="matriz_atencao.png", help="PNG de saida (padrao: %(default)s)")
    parser.add_argument("--text-file", help="texto do painel B (padrao: manual de referencia do Python); "
                                            "com --tree, o trecho que sera tokenizado")
    parser.add_argument("-t", "--length", type=_length, default=64,
                        help="posicoes T do painel B (padrao: %(default)s)")
    parser.add_argument("--variant", choices=VARIANTS, default="tree",
                        help="tree: desenho puro; smol: SmolLM3 com a posicao 0 sempre visivel (sink)")
    parser.add_argument("--tree", help="arvore gravada por build_tree.py (tokenizador e corpus reais): o painel B "
                                       "passa a usar essa arvore e IDs do tokenizador")
    parser.add_argument("--tokenizer", help="com --tree e --text-file: tokenizador do trecho "
                                            "(padrao: o registrado na arvore)")
    parser.add_argument("--ids", help="com --tree: arquivo com os IDs do trecho "
                                      "(lista JSON ou numeros separados por espaco ou virgula)")
    parser.add_argument("--start", type=_start, help="com --tree: primeiro token da janela (padrao: 0)")
    return parser


def _check_options(parser: argparse.ArgumentParser, args) -> None:
    """Combinacoes invalidas de opcoes terminam com a saida 2 do argparse."""
    if not args.tree:
        for flag, value in (("--ids", args.ids), ("--tokenizer", args.tokenizer), ("--start", args.start)):
            if value is not None:
                parser.error(f"{flag} so vale junto com --tree")
    elif args.ids and args.text_file:
        parser.error("com --tree use --text-file (texto) ou --ids (IDs), nao os dois")
    elif not args.ids and not args.text_file:
        parser.error("com --tree informe o trecho: --text-file (texto, tokenizado aqui) ou --ids")
    elif args.ids and args.tokenizer:
        parser.error("--tokenizer so vale junto com --text-file")


def _python_manual() -> str:
    try:
        from pydoc_data import topics
    except ImportError:
        raise ValueError("sem corpus embutido neste Python; informe --text-file") from None
    return "\n".join(topics.topics.values())


def _report(label: str, case: Case) -> str:
    stats = summary(case)
    return (f"{label}: V={len(case.vocab)}, D={case.depth}, T={len(case.tokens)}, celulas causais={stats['cells']}, "
            f"media {stats['mean_layers']:.2f} de {case.depth} camadas por celula, "
            f"{100 * stats['fraction']:.1f}% da atencao causal densa, "
            f"{100 * stats['full_share']:.1f}% das celulas lidas por todas as camadas")


def _token_case(args) -> Case:
    """Painel B com a arvore real: IDs de um arquivo (--ids) ou de um texto tokenizado com o tokenizador da arvore."""
    tree = build_tree.load_tree(args.tree)
    if args.ids:
        stream, origin = read_ids(Path(args.ids).read_text(encoding="utf-8")), Path(args.ids).name
    else:
        name = args.tokenizer or tree.get("tokenizer")
        if not name:
            raise ValueError("a arvore nao registra o tokenizador: informe --tokenizer")
        tokenizer = load_tokenizer(name)
        if len(tokenizer) > tree["vocab"]:
            raise ValueError(f"o tokenizador {name} tem {len(tokenizer)} IDs e a arvore so {tree['vocab']}: "
                             "nao e o tokenizador que construiu essa arvore")
        stream = encode_text(tokenizer, Path(args.text_file).read_text(encoding="utf-8"))
        origin = Path(args.text_file).name
    start = args.start or 0
    return tree_case(tree, window(stream, args.length, start), args.variant, window_start=start, window_source=origin)


def _scale_case(args) -> tuple[Case, str]:
    """Painel B: o caso e o nome do corpus no relatorio."""
    if args.tree:
        return _token_case(args), f"arvore {Path(args.tree).name}"
    if args.text_file:
        text, source = Path(args.text_file).read_text(encoding="utf-8"), Path(args.text_file).name
        return words_case(text, args.length, args.variant, source), source
    return (words_case(_python_manual(), args.length, args.variant, "manual de referência do Python"),
            "manual de referencia do Python")


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _check_options(parser, args)
    try:
        genesis = genesis_case(args.variant)
        scale, corpus_name = _scale_case(args)
        fig, _ = build_figure(genesis, scale)
        out = Path(args.output).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=fig.dpi)
    except (OSError, ValueError) as error:
        print(f"{PROG}: erro: {error}", file=sys.stderr)
        return 1

    print(_report("painel A (Genesis 1:1, arvore do PNG)", genesis), file=sys.stderr)
    origin = "".join(f", {label}={value}" for label, value in (("tokenizador", scale.tokenizer), ("fonte", scale.source))
                     if args.tree and value)
    print(_report(f"painel B ({corpus_name})", scale) + f", corpus={scale.corpus_tokens} tokens{origin}, "
          f"janela a partir do token {scale.window_start}", file=sys.stderr)
    if args.variant == "smol":
        print("variante smol: a posicao 0 (sink) e visivel em todas as camadas; a coluna 0 e lida por D camadas",
              file=sys.stderr)
    else:
        print("variante tree: desenho puro, sem sink (o sink aprendido nao e uma coluna da matriz)", file=sys.stderr)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
