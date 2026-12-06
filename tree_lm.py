"""
tree_lm - LLM cujo roteador de cada camada e um nivel da arvore de Huffman.

Referencia (nao otimizada) do desenho; o objetivo e fixar a semantica e permitir
testar as invariantes, nao ser rapida:

  - camadas = niveis da arvore: L = profundidade maxima dos codigos de Huffman
    do vocabulario inteiro (raiz com todos os IDs, cada folha com um so ID);
  - a camada l emite o bit l do codigo de Huffman do proximo token, a partir da
    saida da propria camada (pos-FFN): softmax hierarquico distribuido pelas
    camadas. A folha alcancada e o token previsto; nao ha LM head;
  - a atencao da camada l so le as chaves cujo codigo (do token de ENTRADA)
    comeca com o caminho decidido nas camadas anteriores; a camada 1 (a raiz)
    le todo o contexto. Um logit de sink aprendido absorve a massa quando a
    subarvore nao tem nenhuma chave;
  - as camadas 2..L tem 2 modulos (Q, K, V, O e FFN); o ultimo bit do caminho
    escolhe um deles por token, entao so um modulo roda por token. As chaves
    usam o modulo do ultimo bit do proprio codigo, de modo que Q e K de um mesmo
    modulo sempre se encontram;
  - folha alcancada antes da camada L: o no e absorvente (nao ha mais decisao;
    a camada continua lendo so as ocorrencias desse token). Esta referencia roda
    todas as camadas; saida antecipada fica para uma otimizacao posterior.

No treino o caminho vem do alvo (teacher forcing) e todas as camadas rodam em
paralelo. Na inferencia o caminho vem dos bits decididos, uma camada por vez.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from token_partition import huffman_codes


class TreeSpec:
    """Tabelas da arvore de Huffman do vocabulario, em tensores.

    Nos tem IDs globais (a raiz e o 0, ordenados por profundidade e prefixo).
    Por token y e camada l (1..L): `anc[y, l]` e o no na profundidade
    min(l - 1, len(codigo)), `bit_table[y, l]` e o bit l do codigo (-1 se o
    codigo termina antes) e `lastbit[y, l]` e o ultimo bit do caminho ate esse
    no, que escolhe o modulo da camada.
    """

    def __init__(self, codes: list[str]):
        vocab = len(codes)
        if vocab < 2:
            raise ValueError("o vocabulario precisa de ao menos 2 tokens")
        token_of = {code: token for token, code in enumerate(codes)}
        if len(token_of) != vocab:
            raise ValueError("codigos repetidos")

        prefixes = {""}
        for code in codes:
            prefixes.update(code[:i] for i in range(1, len(code) + 1))
        ordered = sorted(prefixes, key=lambda prefix: (len(prefix), prefix))
        node_of = {prefix: index for index, prefix in enumerate(ordered)}

        child = [[-1, -1] for _ in ordered]
        node_token = [-1] * len(ordered)
        router_row = [-1] * len(ordered)
        rows = 0
        for prefix in ordered:
            node = node_of[prefix]
            if prefix in token_of:
                if prefix + "0" in node_of or prefix + "1" in node_of:
                    raise ValueError(f"codigo '{prefix}' e prefixo de outro codigo")
                node_token[node] = token_of[prefix]
            else:
                if prefix + "0" not in node_of or prefix + "1" not in node_of:
                    raise ValueError(f"no interno '{prefix}' sem os dois filhos")
                child[node] = [node_of[prefix + "0"], node_of[prefix + "1"]]
                router_row[node] = rows
                rows += 1

        layers = max(len(code) for code in codes)
        bit_table = torch.full((vocab, layers + 1), -1, dtype=torch.long)
        anc = torch.zeros((vocab, layers + 1), dtype=torch.long)
        for token, code in enumerate(codes):
            for layer in range(1, layers + 1):
                if layer <= len(code):
                    bit_table[token, layer] = int(code[layer - 1])
                anc[token, layer] = node_of[code[:min(layer - 1, len(code))]]
        node_lastbit = torch.tensor([int(prefix[-1]) if prefix else 0 for prefix in ordered])

        self.codes = codes
        self.vocab = vocab
        self.layers = layers
        self.n_nodes = len(ordered)
        self.n_internal = rows
        self.code_len = torch.tensor([len(code) for code in codes])
        self.bit_table = bit_table
        self.anc = anc
        self.node_lastbit = node_lastbit
        self.lastbit = node_lastbit[anc]
        self.child = torch.tensor(child)
        self.node_token = torch.tensor(node_token)
        self.router_row = torch.tensor(router_row)

    @classmethod
    def from_counts(cls, counts: list[int]) -> "TreeSpec":
        return cls(huffman_codes(counts))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class ModuleLinear(nn.Module):
    """Linear com `modules` conjuntos de pesos; cada token usa so o indicado por `bits`.

    Na GPU em bfloat16 os tokens sao ordenados por modulo e uma so F.grouped_mm faz a conta de
    todos, sem sincronizar com a CPU. O caminho com mascaras booleanas e a referencia (e o da
    CPU): cada `.any()` e cada indexacao booleana sincroniza, 7 vezes no forward e 5 no backward
    por chamada com 2 modulos, ~2.800 por passo do SmolTreeFull D = 22 com --grad-checkpoint.
    Medido numa H100 quase ociosa (4x256, bf16): 1,04 -> 0,67 s/passo."""

    def __init__(self, modules: int, d_in: int, d_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(modules, d_in, d_out) * d_in ** -0.5)

    def forward(self, x, bits):
        if self.weight.shape[0] == 1:
            return x @ self.weight[0]
        if x.is_cuda and x.dtype == self.weight.dtype == torch.bfloat16:
            return self._grouped(x, bits)
        out = x.new_zeros(*x.shape[:-1], self.weight.shape[2])
        for module in range(self.weight.shape[0]):
            chosen = bits == module
            if chosen.any():
                out[chosen] = x[chosen] @ self.weight[module]
        return out

    def _grouped(self, x, bits):
        flat, bits = x.reshape(-1, x.shape[-1]), bits.reshape(-1)
        order = torch.argsort(bits, stable=True)                        # tokens do modulo 0 primeiro
        inverse = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=order.device))
        # fim de cada grupo, contado na GPU: nenhum tamanho passa pela CPU
        ends = torch.stack([(bits == module).sum() for module in range(self.weight.shape[0])]).cumsum(0).to(torch.int32)
        out = F.grouped_mm(flat.index_select(0, order), self.weight, offs=ends)
        return out.index_select(0, inverse).view(*x.shape[:-1], self.weight.shape[2])


class TreeLayer(nn.Module):
    """Camada l: atencao restrita pelo caminho + FFN, com 2 modulos (1 na camada 1)."""

    def __init__(self, layer: int, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        modules = 1 if layer == 1 else 2
        self.layer = layer
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.router_norm = RMSNorm(d_model)
        self.wq = ModuleLinear(modules, d_model, d_model)
        self.wk = ModuleLinear(modules, d_model, d_model)
        self.wv = ModuleLinear(modules, d_model, d_model)
        self.wo = ModuleLinear(modules, d_model, d_model)
        self.up = ModuleLinear(modules, d_model, d_ff)
        self.down = ModuleLinear(modules, d_ff, d_model)
        self.sink = nn.Parameter(torch.zeros(modules, n_heads))

    def _heads(self, x):
        batch, length, _ = x.shape
        return x.view(batch, length, self.n_heads, self.d_head).transpose(1, 2)

    def project_kv(self, h, key_bits):
        normed = self.norm1(h)
        return self._heads(self.wk(normed, key_bits)), self._heads(self.wv(normed, key_bits))

    def attend(self, h, k, v, mask, query_bits):
        """`mask` (B, Tq, Tk) diz quais chaves cada consulta pode ler."""
        q = self._heads(self.wq(self.norm1(h), query_bits))
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.d_head)
        scores = scores.masked_fill(~mask[:, None], float("-inf"))
        sink = self.sink[query_bits].permute(0, 2, 1)[..., None]
        probs = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
        out = (probs @ v).transpose(1, 2).reshape(h.shape)
        return h + self.wo(out, query_bits)

    def feed_forward(self, a, query_bits):
        return a + self.down(F.gelu(self.up(self.norm2(a), query_bits)), query_bits)


class TreeLM(nn.Module):
    def __init__(self, spec: TreeSpec, d_model: int = 64, n_heads: int = 4,
                 d_ff: int | None = None, max_len: int = 256):
        super().__init__()
        self.spec = spec
        self.embed = nn.Embedding(spec.vocab, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.layers = nn.ModuleList(
            TreeLayer(layer, d_model, n_heads, d_ff or 4 * d_model)
            for layer in range(1, spec.layers + 1))
        # um vetor por no interno (V - 1): a camada l usa os da profundidade l - 1
        self.node_weight = nn.Parameter(torch.randn(spec.n_internal, d_model) * 0.02)
        self.node_bias = nn.Parameter(torch.zeros(spec.n_internal))
        for name in ("code_len", "bit_table", "anc", "node_lastbit", "lastbit",
                     "child", "node_token", "router_row"):
            self.register_buffer(name, getattr(spec, name), persistent=False)

    # --- pecas comuns ---------------------------------------------------------

    def attention_mask(self, tokens, targets, layer: int):
        """(B, T, T): a consulta t le a chave s se s <= t e o no da chave
        (prefixo do codigo do token de entrada) e o no do caminho do alvo."""
        length = tokens.shape[1]
        causal = torch.tril(torch.ones(length, length, dtype=torch.bool, device=tokens.device))
        query_node = self.anc[targets, layer]
        key_node = self.anc[tokens, layer]
        return causal[None] & (query_node[:, :, None] == key_node[:, None, :])

    def router_logits(self, layer: TreeLayer, h_out, node):
        """Logit do bit da camada, no no `node` (B, T); `active` e falso nas folhas."""
        row = self.router_row[node]
        safe = row.clamp(min=0)
        x = layer.router_norm(h_out)
        return (self.node_weight[safe] * x).sum(-1) + self.node_bias[safe], row >= 0

    # --- treino: todas as camadas em paralelo, caminho = alvo -------------------

    def forward_logits(self, tokens, targets):
        """Logits dos bits por camada, com teacher forcing: (z, active), (L, B, T)."""
        length = tokens.shape[1]
        h = self.embed(tokens) + self.pos(torch.arange(length, device=tokens.device))
        logits, actives = [], []
        for number, layer in enumerate(self.layers, start=1):
            mask = self.attention_mask(tokens, targets, number)
            if number == 1:
                query_bits = key_bits = torch.zeros_like(tokens)
            else:
                query_bits = self.lastbit[targets, number]
                key_bits = self.lastbit[tokens, number]
            k, v = layer.project_kv(h, key_bits)
            a = layer.attend(h, k, v, mask, query_bits)
            h = layer.feed_forward(a, query_bits)
            z, active = self.router_logits(layer, h, self.anc[targets, number])
            logits.append(z)
            actives.append(active)
        return torch.stack(logits), torch.stack(actives)

    def token_nll(self, tokens, targets):
        """-log P(alvo | contexto) por posicao, em nats: soma de BCE nos bits do codigo."""
        z, active = self.forward_logits(tokens, targets)
        bits = self.bit_table[targets][..., 1:].permute(2, 0, 1).clamp(min=0).to(z.dtype)
        return ((F.softplus(z) - bits * z) * active).sum(0)

    def loss(self, tokens, targets):
        return self.token_nll(tokens, targets).mean()

    # --- inferencia: uma posicao por vez, caminho = bits decididos ---------------

    def new_cache(self):
        count = len(self.layers)
        return {"k": [None] * count, "v": [None] * count, "node": [None] * count, "pos": 0}

    @torch.no_grad()
    def step(self, cache, token, forced_target=None, greedy: bool = True, generator=None):
        """Processa um token de entrada (B,) e desce pela arvore.

        Com `forced_target` o caminho e o do alvo (prefill/teste); sem ele, cada
        bit e o argmax (`greedy`) ou uma amostra de Bernoulli do roteador.
        Devolve (token previsto (B,), logits (L, B), active (L, B)).
        """
        batch = token.shape[0]
        position = torch.tensor([cache["pos"]], device=token.device)
        h = self.embed(token)[:, None] + self.pos(position)
        node = torch.zeros(batch, dtype=torch.long, device=token.device)
        logits, actives = [], []
        for number, layer in enumerate(self.layers, start=1):
            if number == 1:
                query_bits = key_bits = torch.zeros(batch, 1, dtype=torch.long, device=token.device)
            else:
                query_bits = self.node_lastbit[node][:, None]
                key_bits = self.lastbit[token, number][:, None]
            k_new, v_new = layer.project_kv(h, key_bits)
            index = number - 1
            key_node = self.anc[token, number][:, None]
            if cache["k"][index] is None:
                cache["k"][index], cache["v"][index], cache["node"][index] = k_new, v_new, key_node
            else:
                cache["k"][index] = torch.cat([cache["k"][index], k_new], dim=2)
                cache["v"][index] = torch.cat([cache["v"][index], v_new], dim=2)
                cache["node"][index] = torch.cat([cache["node"][index], key_node], dim=1)
            mask = (cache["node"][index] == node[:, None])[:, None, :]
            a = layer.attend(h, cache["k"][index], cache["v"][index], mask, query_bits)
            h = layer.feed_forward(a, query_bits)
            z, active = self.router_logits(layer, h, node[:, None])
            z, active = z[:, 0], active[:, 0]
            if forced_target is not None:
                bit = self.bit_table[forced_target, number].clamp(min=0)
            elif greedy:
                bit = (z > 0).long()
            else:
                bit = torch.bernoulli(torch.sigmoid(z), generator=generator).long()
            node = torch.where(active, self.child[node, bit], node)
            logits.append(z)
            actives.append(active)
        cache["pos"] += 1
        return self.node_token[node], torch.stack(logits), torch.stack(actives)

    @torch.no_grad()
    def forward_incremental(self, tokens, targets):
        """Mesmos (z, active) de `forward_logits`, calculados posicao a posicao com cache."""
        cache = self.new_cache()
        logits, actives = [], []
        for t in range(tokens.shape[1]):
            _, z, active = self.step(cache, tokens[:, t], forced_target=targets[:, t])
            logits.append(z)
            actives.append(active)
        return torch.stack(logits, dim=-1), torch.stack(actives, dim=-1)

    @torch.no_grad()
    def generate(self, prompt, n_new: int, greedy: bool = True, generator=None):
        """Prefill com teacher forcing (igual ao treino) e depois descida token a token."""
        cache = self.new_cache()
        for t in range(prompt.shape[1] - 1):
            self.step(cache, prompt[:, t], forced_target=prompt[:, t + 1])
        out, token = [prompt], prompt[:, -1]
        for _ in range(n_new):
            token, _, _ = self.step(cache, token, greedy=greedy, generator=generator)
            out.append(token[:, None])
        return torch.cat(out, dim=1)
