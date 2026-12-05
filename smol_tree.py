"""
smol_tree - desenho de arvore de Huffman sobre o SmolLM3, em duas formas com o mesmo nucleo.

  SmolTree      adaptador: base pre-treinada congelada + dois modulos LoRA por projecao;
  SmolTreeFull  modelo nativo totalmente treinavel: dois modulos reais por camada (copias dos
                pesos pre-treinados, ou aleatorios para treinar do zero), sem LoRA.

Em ambas:
  - cabeca hierarquica: um vetor (e um vies) por no interno da arvore de Huffman do
    vocabulario (V - 1); o bit j do codigo do proximo token sai da camada `emit[j]`, sobre
    a saida normalizada dessa camada (sem LM head);
  - atencao restrita pela subarvore do caminho ja decidido, com a posicao 0 sempre visivel
    (o SmolLM3 ja usa o primeiro token como sink, entao nenhuma linha fica vazia);
  - o ultimo bit do caminho escolhe um modulo por token (as chaves usam o ultimo bit do
    proprio codigo), entao so um modulo roda por token;
  - cronograma niveis -> camadas: "even" espaca os bits e a ultima camada emite o ultimo
    (identidade quando profundidade == camadas); "end" emite todos na ultima camada, sem
    restricao nem modulos (so a cabeca hierarquica, usada como controle).

O forward reimplementa as camadas do SmolLM3 (GQA, NoPE, RoPE, SwiGLU) e, sem restricao e
com os modulos iguais, reproduz o modelo original.

A atencao usa por padrao a mascara densa (B, T, T), a referencia. `set_attention("flex")` ou
`set_attention("fa4")` troca por tree_attention: consultas e chaves reordenadas por no e um
kernel por blocos (FlexAttention do PyTorch ou FlashAttention-4 do Kernel Hub) que so calcula
os blocos com celulas visiveis; o resultado e o mesmo, a menos de arredondamento.
"""
import math
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

import tree_attention
import tree_lm

PROJECTIONS = (("self_attn", "q_proj", "q"), ("self_attn", "k_proj", "k"), ("self_attn", "v_proj", "k"),
               ("self_attn", "o_proj", "q"), ("mlp", "gate_proj", "q"), ("mlp", "up_proj", "q"),
               ("mlp", "down_proj", "q"))  # (bloco, projecao, de quem vem o bit do modulo)


def emit_schedule(n_layers: int, depth: int, mode: str = "even") -> list[int]:
    """Camada (1..n_layers) depois da qual sai o bit j = 1..depth do codigo.

    "even": bits espacados, o ultimo na ultima camada (identidade se depth == n_layers).
    "end": todos os bits na ultima camada, a partir do mesmo estado final; so a cabeca
    muda (nenhuma restricao nem modulo), o controle do custo da cabeca hierarquica.
    """
    if mode == "end":
        return [n_layers] * depth
    if mode != "even":
        raise ValueError(f"modo de emissao desconhecido: {mode}")
    if depth > n_layers:
        raise ValueError(f"a arvore tem profundidade {depth} e o modelo so {n_layers} camadas")
    return [math.ceil(j * n_layers / depth) for j in range(1, depth + 1)]


class Schedule:
    """Por camada l (1..n): bits ja decididos antes dela e a lista de bits que ela emite."""

    def __init__(self, n_layers: int, depth: int, mode: str = "even"):
        self.emit = emit_schedule(n_layers, depth, mode)
        self.decided = [0] * (n_layers + 1)
        self.emits: list[list[int]] = [[] for _ in range(n_layers + 1)]
        for layer in range(1, n_layers + 1):
            self.decided[layer] = sum(1 for e in self.emit if e < layer)
            self.emits[layer] = [j for j, e in enumerate(self.emit, 1) if e == layer]


class PathLoRA(nn.Module):
    """Adaptadores LoRA por modulo; cada token usa so o modulo indicado por `bits`."""

    def __init__(self, modules: int, d_in: int, d_out: int, rank: int, alpha: float):
        super().__init__()
        self.scale = alpha / rank
        self.a = nn.Parameter(torch.randn(modules, d_in, rank) * d_in ** -0.5)
        self.b = nn.Parameter(torch.zeros(modules, rank, d_out))

    def forward(self, x, bits):
        out = x.new_zeros(*x.shape[:-1], self.b.shape[2])
        for module in range(self.a.shape[0]):
            chosen = bits == module
            if chosen.any():
                out[chosen] = (x[chosen] @ self.a[module].to(x.dtype)) @ self.b[module].to(x.dtype)
        return out * self.scale


def config_for_layers(config, n_layers: int):
    """Copia da config com outro numero de camadas (padrao NoPE e tipos de camada sao recalculados)."""
    if n_layers == config.num_hidden_layers:
        return config
    values = config.to_dict()
    values.update(num_hidden_layers=n_layers, no_rope_layers=None, layer_types=None)
    return type(config)(**values)


def layer_map(n_base: int, n_new: int) -> list[int]:
    """Camada da base que inicializa cada camada nova: subconjunto igualmente espacado (com a
    primeira e a ultima) quando ha menos camadas, repeticoes quando ha mais."""
    if n_new == n_base:
        return list(range(n_base))
    if n_new == 1:
        return [n_base - 1]
    return [round(i * (n_base - 1) / (n_new - 1)) for i in range(n_new)]


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(q, k, cos_sin):
    cos, sin = (t.unsqueeze(1) for t in cos_sin)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def attend(q, k, v, mask, scaling):
    """q (B,H,T,dh), k e v (B,Hkv,T,dh), mask (B,T,T) booleana -> (B,T,H*dh); GQA repete as cabecas KV.

    Com um tree_attention.TreeLayout no lugar da mascara, o backend dele faz a conta."""
    if isinstance(mask, tree_attention.TreeLayout):
        return mask.attend(q, k, v, scaling)
    batch, heads, length, d_head = q.shape
    groups = heads // k.shape[1]
    k = k[:, :, None].expand(batch, k.shape[1], groups, length, d_head).reshape(batch, heads, length, d_head)
    v = v[:, :, None].expand(batch, v.shape[1], groups, length, d_head).reshape(batch, heads, length, d_head)
    scores = (q @ k.transpose(-1, -2)) * scaling
    scores = scores.masked_fill(~mask[:, None], float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1).to(v.dtype)
    return (probs @ v).transpose(1, 2).reshape(batch, length, heads * d_head)


class RMSNorm(nn.Module):
    """Igual ao do SmolLM3: calcula em float32 e multiplica o peso depois de voltar ao tipo da entrada."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)).to(dtype)


class TreeRunner(nn.Module):
    """Nucleo comum: cronograma, cabeca hierarquica, mascaras, forward em paralelo, perda e geracao.

    As subclasses definem `_embed`, `_rotary`, `_layer` e `_unembedding`."""

    def __init__(self, spec: tree_lm.TreeSpec, n_layers: int, d_model: int, eps: float,
                 restrict: bool, emit: str, emit_norm_init):
        super().__init__()
        self.spec = spec
        self.restrict = restrict
        self.grad_checkpoint = False
        self.attention_backend = None
        self.n_layers = n_layers
        self.eps = eps
        self.schedule = Schedule(n_layers, spec.layers, emit)
        self.node_weight = nn.Parameter(torch.zeros(spec.n_internal, d_model))
        self.node_bias = nn.Parameter(torch.zeros(spec.n_internal))
        self.emit_norm = nn.Parameter(emit_norm_init.detach().float()[None].repeat(spec.layers, 1))
        for name in ("anc", "lastbit", "node_lastbit", "child", "node_token", "router_row", "bit_table"):
            self.register_buffer(name, getattr(spec, name), persistent=False)

    # --- cabeca -----------------------------------------------------------------

    @torch.no_grad()
    def init_head(self, counts: list[int]) -> None:
        """Vetor do no = media (ponderada por frequencia) do unembedding da subarvore da
        direita menos a da esquerda; vies = log da razao das massas. Em h = 0 a cabeca
        reproduz exatamente o prior de unigramas. Calculado na CPU (para um vocabulario de
        128k sao ~2 GB), depois copiado para os parametros."""
        unembed = self._unembedding().detach().float().cpu()
        weights = torch.tensor([max(c, 1) for c in counts], dtype=torch.float64)
        weights = (weights / weights.sum()).float()
        spec = self.spec
        depth = torch.zeros(spec.n_nodes, dtype=torch.long)
        for node in range(spec.n_nodes):                  # ids crescem com a profundidade
            for child in spec.child[node].tolist():
                if child >= 0:
                    depth[child] = depth[node] + 1
        total_u = torch.zeros(spec.n_nodes, unembed.shape[1])
        mass = torch.zeros(spec.n_nodes)
        leaves = (spec.node_token >= 0).nonzero().squeeze(1)
        tokens = spec.node_token[leaves]
        total_u[leaves] = weights[tokens, None] * unembed[tokens]
        mass[leaves] = weights[tokens]
        weight_out = torch.zeros(self.node_weight.shape)
        bias_out = torch.zeros(self.node_bias.shape)
        for level in range(int(depth.max()) - 1, -1, -1):
            nodes = ((depth == level) & (spec.router_row >= 0)).nonzero().squeeze(1)
            if nodes.numel() == 0:
                continue
            left, right = spec.child[nodes, 0], spec.child[nodes, 1]
            total_u[nodes] = total_u[left] + total_u[right]
            mass[nodes] = mass[left] + mass[right]
            rows = spec.router_row[nodes]
            weight_out[rows] = total_u[right] / mass[right, None] - total_u[left] / mass[left, None]
            bias_out[rows] = torch.log(mass[right] / mass[left])
        self.node_weight.copy_(weight_out)
        self.node_bias.copy_(bias_out)

    @torch.no_grad()
    def init_prior(self, counts: list[int]) -> None:
        """So os vieses: a cabeca comeca no prior de unigramas e os vetores em zero (treino do zero)."""
        self.init_head(counts)
        self.node_weight.zero_()

    # --- forward ------------------------------------------------------------------

    def _norm(self, x, weight):
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * weight

    def _mask(self, query_node, key_node):
        """(B, T, T): a consulta t le a chave s se s <= t e os nos coincidem; a posicao 0
        (sink do modelo pre-treinado) fica sempre visivel."""
        batch, length = query_node.shape
        device = query_node.device
        causal = torch.tril(torch.ones(length, length, dtype=torch.bool, device=device))[None]
        if not self.restrict:
            return causal.expand(batch, length, length)
        first_key = (torch.arange(length, device=device) == 0)[None, None, :]
        return causal & ((query_node[:, :, None] == key_node[:, None, :]) | first_key)

    def set_attention(self, backend="dense", **options) -> None:
        """"dense" (mascara (B, T, T), a referencia) ou um backend de tree_attention: "flex", "fa4",
        "emulate" ou um objeto com `block` e `__call__(q, k, v, layout, scaling)`."""
        if isinstance(backend, str):
            backend = None if backend == "dense" else tree_attention.make_backend(backend, **options)
        self.attention_backend = backend

    def _plan(self, query_node, key_node):
        """Mascara densa ou TreeLayout (no backend escolhido) da camada."""
        backend = self.attention_backend
        if backend is None:
            return self._mask(query_node, key_node)
        if not self.restrict:
            query_node = key_node = torch.zeros_like(query_node)
        return tree_attention.TreeLayout(query_node, key_node, backend.block, backend)

    def attention_masks(self, tokens, targets):
        """Mascara de cada camada com teacher forcing (para inspecao e teste)."""
        return [self._mask(self.anc[targets, decided + 1], self.anc[tokens, decided + 1])
                for decided in self.schedule.decided[1:]]

    def _run(self, tokens, targets, free_last: bool = False, greedy: bool = True, generator=None):
        """Todas as camadas em paralelo. Caminho = alvo (teacher forcing); com `free_last`
        a ultima posicao desce pela arvore decidindo cada bit.
        Devolve (logits (D,B,T), active (D,B,T), no final da ultima posicao, h final)."""
        schedule = self.schedule
        batch, length = tokens.shape
        device = tokens.device
        h = self._embed(tokens)
        positions = torch.arange(length, device=device)[None].expand(batch, length)
        cos_sin = self._rotary(h, positions)
        last_node = torch.zeros(batch, dtype=torch.long, device=device)
        logits, actives = [], []
        plans = {}                     # camadas com os mesmos bits decididos tem a mesma mascara
        for layer in range(1, self.n_layers + 1):
            decided = schedule.decided[layer]
            query_node = self.anc[targets, decided + 1]
            key_node = self.anc[tokens, decided + 1]
            query_last = self.lastbit[targets, decided + 1]
            if free_last:
                query_node, query_last = query_node.clone(), query_last.clone()
                query_node[:, -1] = last_node
                query_last[:, -1] = self.node_lastbit[last_node]
            if decided not in plans:
                plans[decided] = self._plan(query_node, key_node)
            mask = plans[decided]
            qbits = query_last if decided >= 1 else None
            kbits = self.lastbit[tokens, decided + 1] if decided >= 1 else None
            step = partial(self._layer, layer - 1)
            if self.grad_checkpoint and torch.is_grad_enabled():
                h = checkpoint(step, h, mask, qbits, kbits, cos_sin, use_reentrant=False)
            else:
                h = step(h, mask, qbits, kbits, cos_sin)
            for level in schedule.emits[layer]:
                node = self.anc[targets, level]                 # no de profundidade level - 1 de cada alvo
                if free_last:
                    node = node.clone()
                    node[:, -1] = last_node
                row = self.router_row[node]
                safe = row.clamp(min=0)
                x = self._norm(h, self.emit_norm[level - 1])
                z = (self.node_weight[safe].float() * x).sum(-1) + self.node_bias[safe].float()
                active = row >= 0
                logits.append(z)
                actives.append(active)
                if free_last:
                    bit = (z[:, -1] > 0).long() if greedy else torch.bernoulli(torch.sigmoid(z[:, -1]), generator=generator).long()
                    last_node = torch.where(active[:, -1], self.child[last_node, bit], last_node)
        return torch.stack(logits), torch.stack(actives), last_node, h

    def token_nll(self, tokens, targets):
        """-log P(alvo | contexto) por posicao, em nats."""
        z, active, _, _ = self._run(tokens, targets)
        bits = self.bit_table[targets][..., 1:].permute(2, 0, 1).clamp(min=0).to(z.dtype)
        return ((F.softplus(z) - bits * z) * active).sum(0)

    def loss(self, tokens, targets):
        return self.token_nll(tokens, targets).mean()

    def prior_nll(self, targets):
        """-log do prior de unigramas que a cabeca da (so os vieses, h = 0)."""
        nll = torch.zeros(targets.shape, device=targets.device)
        for level in range(1, self.spec.layers + 1):
            node = self.anc[targets, level]
            row = self.router_row[node]
            z = self.node_bias[row.clamp(min=0)].float()
            bit = self.bit_table[targets, level].clamp(min=0).float()
            nll = nll + (F.softplus(z) - bit * z) * (row >= 0)
        return nll

    @torch.no_grad()
    def generate(self, prompt, n_new: int, greedy: bool = True, generator=None):
        """Geracao de referencia sem cache: reprocessa a sequencia inteira a cada token."""
        sequence = prompt
        for _ in range(n_new):
            targets = torch.cat([sequence[:, 1:], sequence[:, :1]], dim=1)   # o da ultima posicao e ignorado
            _, _, node, _ = self._run(sequence, targets, free_last=True, greedy=greedy, generator=generator)
            sequence = torch.cat([sequence, self.node_token[node][:, None]], dim=1)
        return sequence

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]


class SmolTree(TreeRunner):
    """Adaptador: base pre-treinada congelada + modulos LoRA por caminho + cabeca hierarquica."""

    def __init__(self, base, spec: tree_lm.TreeSpec, rank: int = 8, alpha: float = 16.0,
                 restrict: bool = True, emit: str = "even"):
        config = base.config
        if spec.vocab != config.vocab_size:
            raise ValueError(f"vocabulario da arvore ({spec.vocab}) != do modelo ({config.vocab_size})")
        super().__init__(spec, config.num_hidden_layers, config.hidden_size, config.rms_norm_eps,
                         restrict, emit, base.model.norm.weight)
        self.base = base
        for parameter in base.parameters():
            parameter.requires_grad_(False)
        self.n_heads = config.num_attention_heads
        self.n_kv = config.num_key_value_heads
        self.d_head = getattr(config, "head_dim", None) or config.hidden_size // self.n_heads
        self.lora = nn.ModuleDict()
        if rank > 0:
            for index, block in enumerate(base.model.layers):
                if self.schedule.decided[index + 1] == 0:
                    continue          # antes do primeiro bit nao ha caminho: so a base
                for part, name, _ in PROJECTIONS:
                    linear = getattr(getattr(block, part), name)
                    self.lora[f"{index}_{name}"] = PathLoRA(2, linear.in_features, linear.out_features, rank, alpha)

    def _embed(self, tokens):
        return self.base.model.embed_tokens(tokens)

    def _rotary(self, h, positions):
        return self.base.model.rotary_emb(h, positions)

    def _unembedding(self):
        return self.base.get_output_embeddings().weight

    def _proj(self, index, name, linear, x, bits):
        y = linear(x)
        key = f"{index}_{name}"
        if bits is not None and key in self.lora:
            y = y + self.lora[key](x, bits)
        return y

    def _layer(self, index, h, mask, qbits, kbits, cos_sin):
        block = self.base.model.layers[index]
        attn, mlp = block.self_attn, block.mlp
        batch, length, _ = h.shape
        x = block.input_layernorm(h)
        q = self._proj(index, "q_proj", attn.q_proj, x, qbits).view(batch, length, self.n_heads, self.d_head).transpose(1, 2)
        k = self._proj(index, "k_proj", attn.k_proj, x, kbits).view(batch, length, self.n_kv, self.d_head).transpose(1, 2)
        v = self._proj(index, "v_proj", attn.v_proj, x, kbits).view(batch, length, self.n_kv, self.d_head).transpose(1, 2)
        if getattr(attn, "use_rope", True):
            q, k = apply_rope(q, k, cos_sin)
        out = attend(q, k, v, mask, attn.scaling)
        h = h + self._proj(index, "o_proj", attn.o_proj, out, qbits)
        x = block.post_attention_layernorm(h)
        gate = self._proj(index, "gate_proj", mlp.gate_proj, x, qbits)
        up = self._proj(index, "up_proj", mlp.up_proj, x, qbits)
        return h + self._proj(index, "down_proj", mlp.down_proj, F.silu(gate) * up, qbits)


class NativeLayer(nn.Module):
    """Camada do SmolLM3 com `modules` conjuntos reais de pesos (1 antes do primeiro bit, 2 depois)."""

    def __init__(self, config, modules: int, use_rope: bool):
        super().__init__()
        d_model, heads, kv = config.hidden_size, config.num_attention_heads, config.num_key_value_heads
        d_head = getattr(config, "head_dim", None) or d_model // heads
        ff = config.intermediate_size
        self.heads, self.kv, self.d_head, self.use_rope = heads, kv, d_head, use_rope
        self.scaling = d_head ** -0.5
        self.input_norm = RMSNorm(d_model, config.rms_norm_eps)
        self.post_norm = RMSNorm(d_model, config.rms_norm_eps)
        self.q = tree_lm.ModuleLinear(modules, d_model, heads * d_head)
        self.k = tree_lm.ModuleLinear(modules, d_model, kv * d_head)
        self.v = tree_lm.ModuleLinear(modules, d_model, kv * d_head)
        self.o = tree_lm.ModuleLinear(modules, heads * d_head, d_model)
        self.gate = tree_lm.ModuleLinear(modules, d_model, ff)
        self.up = tree_lm.ModuleLinear(modules, d_model, ff)
        self.down = tree_lm.ModuleLinear(modules, ff, d_model)

    def forward(self, h, mask, qbits, kbits, cos_sin):
        batch, length, _ = h.shape
        x = self.input_norm(h)
        q = self.q(x, qbits).view(batch, length, self.heads, self.d_head).transpose(1, 2)
        k = self.k(x, kbits).view(batch, length, self.kv, self.d_head).transpose(1, 2)
        v = self.v(x, kbits).view(batch, length, self.kv, self.d_head).transpose(1, 2)
        if self.use_rope:
            q, k = apply_rope(q, k, cos_sin)
        h = h + self.o(attend(q, k, v, mask, self.scaling), qbits)
        x = self.post_norm(h)
        return h + self.down(F.silu(self.gate(x, qbits)) * self.up(x, qbits), qbits)


class SmolTreeFull(TreeRunner):
    """Modelo nativo totalmente treinavel: nenhum parametro congelado, nenhum LoRA."""

    def __init__(self, config, spec: tree_lm.TreeSpec, restrict: bool = True, emit: str = "even",
                 dtype: torch.dtype = torch.float32):
        from transformers.models.smollm3.modeling_smollm3 import SmolLM3RotaryEmbedding

        if spec.vocab != config.vocab_size:
            raise ValueError(f"vocabulario da arvore ({spec.vocab}) != do modelo ({config.vocab_size})")
        n_layers = config.num_hidden_layers
        super().__init__(spec, n_layers, config.hidden_size, config.rms_norm_eps, restrict, emit,
                         torch.ones(config.hidden_size))
        no_rope = getattr(config, "no_rope_layers", None) or [1] * n_layers
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.layers = nn.ModuleList(
            NativeLayer(config, 1 if self.schedule.decided[i + 1] == 0 else 2, bool(no_rope[i]))
            for i in range(n_layers))
        self.rotary = SmolLM3RotaryEmbedding(config=config)
        self.to(dtype)

    @classmethod
    def from_base(cls, base, spec: tree_lm.TreeSpec, restrict: bool = True, emit: str = "even",
                  dtype: torch.dtype = torch.float32, n_layers: int | None = None) -> "SmolTreeFull":
        """Copia os pesos pre-treinados; os dois modulos de cada camada comecam iguais.

        `n_layers` (padrao: as da base) permite derivar a profundidade da arvore: cada camada
        nova copia a camada da base indicada por `layer_map` e herda o RoPE/NoPE dela."""
        n_base = base.config.num_hidden_layers
        n_layers = n_layers or n_base
        mapping = layer_map(n_base, n_layers)
        model = cls(config_for_layers(base.config, n_layers), spec, restrict=restrict, emit=emit, dtype=dtype)
        model.layer_map = mapping
        with torch.no_grad():
            model.embed.weight.copy_(base.model.embed_tokens.weight)
            model.emit_norm.copy_(base.model.norm.weight.float()[None].repeat(spec.layers, 1))
            for native, source in zip(model.layers, mapping):
                block = base.model.layers[source]
                native.use_rope = bool(getattr(block.self_attn, "use_rope", True))
                native.input_norm.weight.copy_(block.input_layernorm.weight)
                native.post_norm.weight.copy_(block.post_attention_layernorm.weight)
                for module, linear in ((native.q, block.self_attn.q_proj), (native.k, block.self_attn.k_proj),
                                       (native.v, block.self_attn.v_proj), (native.o, block.self_attn.o_proj),
                                       (native.gate, block.mlp.gate_proj), (native.up, block.mlp.up_proj),
                                       (native.down, block.mlp.down_proj)):
                    module.weight.copy_(linear.weight.T[None])          # (1, in, out) -> todos os modulos
        return model

    def _embed(self, tokens):
        return self.embed(tokens)

    def _rotary(self, h, positions):
        return self.rotary(h, positions)

    def _unembedding(self):
        return self.embed.weight

    def _layer(self, index, h, mask, qbits, kbits, cos_sin):
        return self.layers[index](h, mask, qbits, kbits, cos_sin)
