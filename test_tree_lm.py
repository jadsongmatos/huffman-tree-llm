"""Tests for tree_lm: tree tables, path-restricted attention masks and the invariants of the model."""
import math

import pytest

torch = pytest.importorskip("torch")

import tree_lm  # noqa: E402

# Arvore do PNG (Genesis 1:1, 11 tokens): codigos por ID de token.
PNG_CODES = ["1010", "1011", "1100", "1101", "1110", "1111", "000", "001", "010", "011", "100"]


def random_counts(vocab: int, seed: int = 0) -> list[int]:
    generator = torch.Generator().manual_seed(seed)
    return (torch.randint(1, 1000, (vocab,), generator=generator) ** 2).tolist()


def make_model(spec: tree_lm.TreeSpec, seed: int = 0) -> tree_lm.TreeLM:
    torch.manual_seed(seed)
    return tree_lm.TreeLM(spec, d_model=32, n_heads=4, d_ff=64, max_len=32)


@pytest.fixture
def spec():
    return tree_lm.TreeSpec.from_counts(random_counts(24))


@pytest.fixture
def model(spec):
    return make_model(spec)


def random_batch(spec, batch: int = 2, length: int = 9, seed: int = 1):
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, spec.vocab, (batch, length), generator=generator)
    targets = torch.randint(0, spec.vocab, (batch, length), generator=generator)
    return tokens, targets


# --- TreeSpec --------------------------------------------------------------

def test_spec_matches_the_png_tree():
    spec = tree_lm.TreeSpec(PNG_CODES)

    assert spec.layers == 4                       # camadas = niveis da arvore
    assert spec.n_nodes == 2 * 11 - 1             # raiz + internos + folhas
    assert spec.n_internal == 10                  # V - 1 vetores de roteador
    assert spec.anc[:, 1].tolist() == [0] * 11    # camada 1: a raiz para todo token
    assert spec.bit_table[0].tolist() == [-1, 1, 0, 1, 0]   # "1010"
    assert spec.bit_table[6].tolist() == [-1, 0, 0, 0, -1]  # "000" termina antes da camada 4
    # nos "1", "10", "101" do caminho de "1010" (IDs por profundidade e prefixo)
    assert spec.anc[0, 2:].tolist() == [2, 5, 12]
    # "000" chega a folha na camada 4 (profundidade 3): o no e a folha do proprio token
    assert spec.node_token[spec.anc[6, 4]].item() == 6


def test_shallow_leaf_is_absorbing():
    spec = tree_lm.TreeSpec(["0", "10", "110", "111"])          # L = 3; o token 0 e folha na profundidade 1

    assert spec.layers == 3
    assert spec.anc[0, 2].item() == spec.anc[0, 3].item()       # continua no mesmo no ...
    assert spec.node_token[spec.anc[0, 3]].item() == 0          # ... que e a folha dele
    assert spec.lastbit[0, 2].item() == spec.lastbit[0, 3].item() == 0   # mesmo modulo (ultimo bit do codigo)
    assert spec.bit_table[0].tolist() == [-1, 0, -1, -1]        # so a camada 1 decide


def test_spec_rejects_codes_that_are_not_a_full_prefix_code():
    with pytest.raises(ValueError):
        tree_lm.TreeSpec(["0", "01", "1"])        # "0" e prefixo de "01"
    with pytest.raises(ValueError):
        tree_lm.TreeSpec(["00", "1"])             # no interno "0" sem o filho "01"
    with pytest.raises(ValueError):
        tree_lm.TreeSpec(["0", "0", "1"])         # codigos repetidos


# --- mascaras de atencao ----------------------------------------------------

def test_attention_masks_follow_the_path_prefix_on_the_png_tree():
    model = make_model(tree_lm.TreeSpec(PNG_CODES))
    tokens = torch.tensor([[10, 0, 6, 1]])        # ·terra, No, ·cé, ·princípio
    targets = torch.tensor([[0, 1, 7, 0]])        # No, ·princípio, us, No

    expected = {
        1: [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]],   # raiz: contexto todo
        2: [[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [1, 1, 0, 1]],
        3: [[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [1, 1, 0, 1]],
        4: [[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 1, 0, 1]],   # chaves vazias: so o sink
    }
    for layer, rows in expected.items():
        mask = model.attention_mask(tokens, targets, layer)[0]
        assert mask.int().tolist() == rows, f"camada {layer}"


# --- estrutura do modelo ----------------------------------------------------

def test_layers_equal_tree_levels_and_modules_per_layer(spec, model):
    assert len(model.layers) == spec.layers
    assert model.layers[0].wq.weight.shape[0] == 1
    assert all(layer.wq.weight.shape[0] == 2 for layer in model.layers[1:])
    assert model.node_weight.shape == (spec.vocab - 1, 32)      # um vetor por no interno


def test_empty_subtree_is_absorbed_by_the_sink(model):
    layer = model.layers[1]
    h = torch.randn(1, 3, 32)
    bits = torch.zeros(1, 3, dtype=torch.long)
    k, v = layer.project_kv(h, bits)
    no_keys = torch.zeros(1, 3, 3, dtype=torch.bool)

    out = layer.attend(h, k, v, no_keys, bits)
    assert not torch.isnan(out).any()
    assert torch.allclose(out, h)                       # sem chaves, a atencao nao contribui

    some_keys = torch.ones(1, 3, 3, dtype=torch.bool)
    layer.sink.data.fill_(20.0)                         # sink forte: absorve quase toda a massa
    assert torch.allclose(layer.attend(h, k, v, some_keys, bits), h, atol=1e-3)
    layer.sink.data.fill_(-20.0)                        # sink fraco: as chaves dominam
    assert not torch.allclose(layer.attend(h, k, v, some_keys, bits), h, atol=1e-3)


def test_only_one_module_runs_per_token():
    linear = tree_lm.ModuleLinear(2, 4, 3)
    x = torch.randn(2, 5, 4)

    linear(x, torch.zeros(2, 5, dtype=torch.long)).sum().backward()
    assert linear.weight.grad[0].abs().sum() > 0
    assert linear.weight.grad[1].abs().sum() == 0               # o outro modulo nao rodou

    bits = torch.tensor([[0, 1, 1, 0, 1], [1, 0, 0, 1, 0]])
    out = linear(x, bits)
    for b in range(2):
        for t in range(5):
            assert torch.allclose(out[b, t], x[b, t] @ linear.weight[bits[b, t]], atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="grouped_mm precisa de CUDA")
@pytest.mark.parametrize("fill", [None, 0, 1])
def test_grouped_cuda_path_matches_the_masked_reference(fill):
    """bf16 on CUDA takes F.grouped_mm (no host sync); outputs and grads match an fp32 reference."""
    generator = torch.Generator().manual_seed(0)
    linear = tree_lm.ModuleLinear(2, 64, 96).cuda().to(torch.bfloat16)
    x = torch.randn(3, 50, 64, generator=generator).cuda().to(torch.bfloat16).requires_grad_()
    bits = torch.randint(0, 2, (3, 50), generator=generator) if fill is None else torch.full((3, 50), fill)
    bits = bits.cuda()
    out = linear(x, bits)
    out.float().square().sum().backward()

    x32 = x.detach().float().requires_grad_()
    w32 = linear.weight.detach().float().requires_grad_()
    reference = torch.where(bits[..., None] == 1, x32 @ w32[1], x32 @ w32[0])
    reference.square().sum().backward()
    for ours, exact in ((out, reference), (x.grad, x32.grad), (linear.weight.grad, w32.grad)):
        assert (ours.float() - exact).norm() <= 1e-2 * exact.norm()      # erro do bf16: ~0,2% medido
    if fill is not None:
        assert linear.weight.grad[1 - fill].abs().sum() == 0      # o modulo sem tokens nao recebe gradiente


# --- invariantes ------------------------------------------------------------

def test_initial_nll_is_about_one_bit_per_code_bit(spec, model):
    tokens, targets = random_batch(spec, batch=4, length=12)
    nll = model.token_nll(tokens, targets)
    expected = spec.code_len[targets].float() * math.log(2)

    assert abs(nll.mean().item() - expected.mean().item()) < 0.1


def test_parallel_forward_matches_incremental_decoding(spec, model):
    tokens, targets = random_batch(spec)
    z_parallel, active_parallel = model.forward_logits(tokens, targets)
    z_step, active_step = model.forward_incremental(tokens, targets)

    assert torch.equal(active_parallel, active_step)
    assert torch.allclose(z_parallel * active_parallel, z_step * active_step, atol=1e-5)


def test_greedy_generation_agrees_with_the_parallel_forward(spec, model):
    prompt = random_batch(spec, batch=2, length=4)[0]
    sequence = model.generate(prompt, n_new=5)

    assert sequence.shape == (2, 9)
    assert int(sequence.min()) >= 0 and int(sequence.max()) < spec.vocab
    z, active = model.forward_logits(sequence[:, :-1], sequence[:, 1:])
    bits = spec.bit_table[sequence[:, 1:]][..., 1:].permute(2, 0, 1)
    generated = slice(prompt.shape[1] - 1, None)       # posicoes cujo alvo foi gerado
    chosen = (z > 0).long()
    assert torch.equal(chosen[:, :, generated][active[:, :, generated]],
                       bits[:, :, generated][active[:, :, generated]])


def covering_batch(spec):
    """Contexto com todos os tokens do vocabulario: toda subarvore tem ao menos uma chave."""
    tokens = torch.arange(spec.vocab)[None]
    targets = random_batch(spec, batch=1, length=spec.vocab, seed=5)[1]
    return tokens, targets, spec.vocab - 1


def test_probabilities_over_the_vocabulary_sum_to_one(spec, model):
    tokens, targets, position = covering_batch(spec)
    total = 0.0
    for candidate in range(spec.vocab):
        trial = targets.clone()
        trial[0, position] = candidate
        total += math.exp(-model.token_nll(tokens, trial)[0, position].item())

    assert total == pytest.approx(1.0, abs=1e-5)


def test_bit_logits_ignore_the_target_bits_they_predict(spec, model):
    tokens, targets, position = covering_batch(spec)
    codes = spec.codes
    for layer in range(1, spec.layers + 1):
        pairs = [(a, b) for a in range(spec.vocab) for b in range(spec.vocab)
                 if a < b and len(codes[a]) >= layer and len(codes[b]) >= layer
                 and codes[a][:layer - 1] == codes[b][:layer - 1]
                 and codes[a][layer - 1] != codes[b][layer - 1]]    # diferem justamente no bit previsto
        assert pairs, f"sem par de tokens com o mesmo prefixo na camada {layer}"
        first, second = pairs[0]
        logits = []
        for candidate in (first, second):
            trial = targets.clone()
            trial[0, position] = candidate
            logits.append(model.forward_logits(tokens, trial)[0])
        # ate a camada `layer`, o logit na posicao nao pode ver o bit que decide
        assert torch.allclose(logits[0][:layer, 0, position], logits[1][:layer, 0, position], atol=1e-6)


def test_logits_are_causal_in_inputs_and_targets(spec, model):
    tokens, targets = random_batch(spec)
    base, _ = model.forward_logits(tokens, targets)
    cut = 4
    other_tokens, other_targets = tokens.clone(), targets.clone()
    other_tokens[:, cut + 1:] = (other_tokens[:, cut + 1:] + 1) % spec.vocab
    other_targets[:, cut + 1:] = (other_targets[:, cut + 1:] + 1) % spec.vocab
    changed, _ = model.forward_logits(other_tokens, other_targets)

    assert torch.allclose(base[:, :, :cut + 1], changed[:, :, :cut + 1], atol=1e-6)


def test_training_reduces_the_loss(spec):
    model = make_model(spec)
    sequence = random_batch(spec, batch=4, length=13, seed=3)[0]
    tokens, targets = sequence[:, :-1], sequence[:, 1:]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = model.loss(tokens, targets).item()
    for _ in range(80):
        optimizer.zero_grad()
        loss = model.loss(tokens, targets)
        loss.backward()
        optimizer.step()

    assert loss.item() < 0.6 * first
