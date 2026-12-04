"""Tests for smol_tree: equivalence with SmolLM3, level->layer schedule, masks, head prior and invariants."""
import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import smol_tree  # noqa: E402
import tree_lm  # noqa: E402

PNG_CODES = ["1010", "1011", "1100", "1101", "1110", "1111", "000", "001", "010", "011", "100"]


def random_counts(vocab: int, seed: int = 0) -> list[int]:
    generator = torch.Generator().manual_seed(seed)
    return (torch.randint(1, 1000, (vocab,), generator=generator) ** 2).tolist()


def make_base(vocab: int, layers: int, seed: int = 0):
    torch.manual_seed(seed)
    config = transformers.SmolLM3Config(
        vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        no_rope_layer_interval=4, tie_word_embeddings=True,
        pad_token_id=0, bos_token_id=None, eos_token_id=None)
    return transformers.SmolLM3ForCausalLM(config).eval()


def randomize_adapters(model: smol_tree.SmolTree, scale: float = 0.2) -> None:
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for lora in model.lora.values():
            lora.b.copy_(torch.randn(lora.b.shape, generator=generator) * scale)
        model.node_weight.copy_(torch.randn(model.node_weight.shape, generator=generator) * 0.5)


@pytest.fixture
def counts():
    return random_counts(24)


@pytest.fixture
def spec(counts):
    return tree_lm.TreeSpec.from_counts(counts)


@pytest.fixture
def identity_model(spec):
    """Camadas = niveis da arvore (o desenho original)."""
    return smol_tree.SmolTree(make_base(spec.vocab, spec.layers), spec, rank=4)


@pytest.fixture
def scheduled_model(spec):
    """Mais camadas do que niveis: os bits ficam espacados."""
    return smol_tree.SmolTree(make_base(spec.vocab, spec.layers + 3), spec, rank=4)


def random_batch(spec, batch: int = 2, length: int = 10, seed: int = 1):
    generator = torch.Generator().manual_seed(seed)
    return (torch.randint(0, spec.vocab, (batch, length), generator=generator),
            torch.randint(0, spec.vocab, (batch, length), generator=generator))


# --- cronograma -----------------------------------------------------------------

def test_schedule_is_the_identity_when_depth_equals_layers():
    assert smol_tree.emit_schedule(6, 6) == [1, 2, 3, 4, 5, 6]


def test_schedule_spaces_the_bits_and_ends_on_the_last_layer():
    emit = smol_tree.emit_schedule(36, 21)

    assert len(emit) == 21 and emit[-1] == 36
    assert all(a < b for a, b in zip(emit, emit[1:]))
    with pytest.raises(ValueError):
        smol_tree.emit_schedule(4, 5)


def test_schedule_tables():
    schedule = smol_tree.Schedule(6, 3)                 # bits depois das camadas 2, 4 e 6

    assert schedule.emit == [2, 4, 6]
    assert schedule.decided[1:] == [0, 0, 1, 1, 2, 2]
    assert schedule.emits[1:] == [[], [1], [], [2], [], [3]]


def test_end_schedule_emits_every_bit_on_the_last_layer():
    schedule = smol_tree.Schedule(6, 3, "end")

    assert schedule.emit == [6, 6, 6]
    assert schedule.decided[1:] == [0] * 6               # nenhuma restricao em nenhuma camada
    assert schedule.emits[6] == [1, 2, 3] and all(not schedule.emits[l] for l in range(1, 6))
    with pytest.raises(ValueError):
        smol_tree.emit_schedule(6, 3, "desconhecido")

# --- equivalencia com o modelo pre-treinado -----------------------------------------

def test_hidden_states_match_the_base_model_without_restriction(spec):
    base = make_base(spec.vocab, spec.layers + 3)
    model = smol_tree.SmolTree(base, spec, rank=4, restrict=False)
    tokens, targets = random_batch(spec)
    with torch.no_grad():
        _, _, _, h = model._run(tokens, targets)
        reference = base.model(input_ids=tokens).last_hidden_state

    assert torch.allclose(base.model.norm(h), reference, atol=1e-5)


def test_zero_initialised_adapters_do_not_change_the_function(spec):
    tokens, targets = random_batch(spec)
    with_lora = smol_tree.SmolTree(make_base(spec.vocab, spec.layers + 3), spec, rank=4)
    without = smol_tree.SmolTree(make_base(spec.vocab, spec.layers + 3), spec, rank=0)
    with torch.no_grad():
        h_with = with_lora._run(tokens, targets)[3]
        h_without = without._run(tokens, targets)[3]

    assert torch.allclose(h_with, h_without, atol=1e-6)


def test_restriction_changes_the_function(spec):
    base = make_base(spec.vocab, spec.layers)
    tokens, targets = random_batch(spec)
    with torch.no_grad():
        restricted = smol_tree.SmolTree(base, spec, rank=0)._run(tokens, targets)[3]
        full = smol_tree.SmolTree(base, spec, rank=0, restrict=False)._run(tokens, targets)[3]

    assert not torch.allclose(restricted, full, atol=1e-4)


# --- mascaras ------------------------------------------------------------------------

def test_masks_follow_the_path_and_keep_position_zero_visible():
    spec = tree_lm.TreeSpec(PNG_CODES)
    model = smol_tree.SmolTree(make_base(spec.vocab, spec.layers), spec, rank=0)
    tokens = torch.tensor([[10, 0, 6, 1]])
    targets = torch.tensor([[0, 1, 7, 0]])

    expected = [
        [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]],   # raiz: contexto todo
        [[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 1]],
        [[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 1]],
        [[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 0, 1]],   # subarvore vazia: so o sink
    ]
    for layer, (mask, rows) in enumerate(zip(model.attention_masks(tokens, targets), expected), start=1):
        assert mask[0].int().tolist() == rows, f"camada {layer}"


# --- cabeca hierarquica ----------------------------------------------------------------

def test_head_init_reproduces_the_unigram_prior(spec, counts, identity_model):
    identity_model.init_head(counts)
    targets = torch.arange(spec.vocab)[None]
    nll = identity_model.prior_nll(targets)[0]
    weights = torch.tensor([max(c, 1) for c in counts], dtype=torch.float64)
    expected = -torch.log(weights / weights.sum()).float()

    assert torch.allclose(nll, expected, atol=1e-4)
    assert torch.exp(-nll).sum().item() == pytest.approx(1.0, abs=1e-4)


def test_head_init_points_the_node_vector_from_left_to_right_unembedding(spec, counts, identity_model):
    identity_model.init_head(counts)
    unembed = identity_model.base.get_output_embeddings().weight.detach().float()
    root_children = spec.child[0].tolist()
    weights = torch.tensor([max(c, 1) for c in counts], dtype=torch.float32)

    def subtree_mean(node):
        tokens = [t for t in range(spec.vocab) if spec.codes[t].startswith(format_prefix(node))]
        w = weights[tokens]
        return (w[:, None] * unembed[tokens]).sum(0) / w.sum()

    def format_prefix(node):
        return "0" if node == root_children[0] else "1"

    expected = subtree_mean(root_children[1]) - subtree_mean(root_children[0])
    assert torch.allclose(identity_model.node_weight[spec.router_row[0]], expected, atol=1e-4)


# --- invariantes --------------------------------------------------------------------------

@pytest.mark.parametrize("fixture", ["identity_model", "scheduled_model"])
def test_probabilities_over_the_vocabulary_sum_to_one(fixture, request, spec):
    model = request.getfixturevalue(fixture)
    randomize_adapters(model)
    tokens = torch.arange(spec.vocab)[None]                 # todo token aparece no contexto
    targets = random_batch(spec, batch=1, length=spec.vocab, seed=5)[1]
    position = spec.vocab - 1
    total = 0.0
    with torch.no_grad():
        for candidate in range(spec.vocab):
            trial = targets.clone()
            trial[0, position] = candidate
            total += math.exp(-model.token_nll(tokens, trial)[0, position].item())

    assert total == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("fixture", ["identity_model", "scheduled_model"])
def test_bit_logits_ignore_the_target_bits_they_predict(fixture, request, spec):
    model = request.getfixturevalue(fixture)
    randomize_adapters(model)
    tokens = torch.arange(spec.vocab)[None]
    targets = random_batch(spec, batch=1, length=spec.vocab, seed=5)[1]
    position = spec.vocab - 1
    codes = spec.codes
    with torch.no_grad():
        for level in range(1, spec.layers + 1):
            pairs = [(a, b) for a in range(spec.vocab) for b in range(spec.vocab)
                     if a < b and len(codes[a]) >= level and len(codes[b]) >= level
                     and codes[a][:level - 1] == codes[b][:level - 1] and codes[a][level - 1] != codes[b][level - 1]]
            assert pairs
            outputs = []
            for candidate in pairs[0]:
                trial = targets.clone()
                trial[0, position] = candidate
                outputs.append(model._run(tokens, trial)[0])
            assert torch.allclose(outputs[0][:level, 0, position], outputs[1][:level, 0, position], atol=1e-5)


def test_logits_are_causal_in_inputs_and_targets(identity_model, spec):
    randomize_adapters(identity_model)
    tokens, targets = random_batch(spec)
    cut = 4
    other_tokens, other_targets = tokens.clone(), targets.clone()
    other_tokens[:, cut + 1:] = (other_tokens[:, cut + 1:] + 1) % spec.vocab
    other_targets[:, cut + 1:] = (other_targets[:, cut + 1:] + 1) % spec.vocab
    with torch.no_grad():
        base = identity_model._run(tokens, targets)[0]
        changed = identity_model._run(other_tokens, other_targets)[0]

    assert torch.allclose(base[:, :, :cut + 1], changed[:, :, :cut + 1], atol=1e-5)


@pytest.mark.parametrize("fixture", ["identity_model", "scheduled_model"])
def test_greedy_generation_agrees_with_the_parallel_forward(fixture, request, spec):
    model = request.getfixturevalue(fixture)
    randomize_adapters(model)
    prompt = random_batch(spec, batch=2, length=5)[0]
    sequence = model.generate(prompt, n_new=3)

    assert sequence.shape == (2, 8)
    assert int(sequence.min()) >= 0 and int(sequence.max()) < spec.vocab
    with torch.no_grad():
        z, active, _, _ = model._run(sequence[:, :-1], sequence[:, 1:])
    bits = spec.bit_table[sequence[:, 1:]][..., 1:].permute(2, 0, 1)
    generated = slice(prompt.shape[1] - 1, None)
    chosen = (z > 0).long()
    assert torch.equal(chosen[:, :, generated][active[:, :, generated]],
                       bits[:, :, generated][active[:, :, generated]])


# --- treino ---------------------------------------------------------------------------------

def test_only_adapters_and_head_are_trainable(identity_model, spec):
    names = {name for name, p in identity_model.named_parameters() if p.requires_grad}

    assert names and all(n.startswith(("lora.", "node_", "emit_norm")) for n in names)
    assert not any(p.requires_grad for p in identity_model.base.parameters())


def test_path_lora_runs_one_module_per_token():
    lora = smol_tree.PathLoRA(2, 4, 3, rank=2, alpha=2.0)
    with torch.no_grad():
        lora.b.normal_()
    x = torch.randn(2, 5, 4)

    lora(x, torch.zeros(2, 5, dtype=torch.long)).sum().backward()
    assert lora.a.grad[0].abs().sum() > 0 and lora.b.grad[0].abs().sum() > 0
    assert lora.a.grad[1].abs().sum() == 0 and lora.b.grad[1].abs().sum() == 0

    bits = torch.tensor([[0, 1, 1, 0, 1], [1, 0, 0, 1, 0]])
    out = lora(x, bits)
    for b in range(2):
        for t in range(5):
            expected = (x[b, t] @ lora.a[bits[b, t]]) @ lora.b[bits[b, t]] * lora.scale
            assert torch.allclose(out[b, t], expected, atol=1e-6)


def test_training_the_adapters_and_head_reduces_the_loss(spec, counts):
    model = smol_tree.SmolTree(make_base(spec.vocab, spec.layers + 2), spec, rank=4)
    model.init_head(counts)
    sequence = random_batch(spec, batch=4, length=13, seed=3)[0]
    tokens, targets = sequence[:, :-1], sequence[:, 1:]
    optimizer = torch.optim.Adam(model.trainable_parameters(), lr=1e-2)
    first = model.loss(tokens, targets).item()
    for _ in range(40):
        optimizer.zero_grad()
        loss = model.loss(tokens, targets)
        loss.backward()
        optimizer.step()

    assert loss.item() < 0.8 * first


# --- modo de emissao tardia (so a cabeca hierarquica) -------------------------------------

@pytest.fixture
def end_model(spec):
    return smol_tree.SmolTree(make_base(spec.vocab, spec.layers + 3), spec, rank=4, emit="end")


def test_end_mode_keeps_the_backbone_untouched_and_has_no_adapters(end_model, spec):
    tokens, targets = random_batch(spec)
    with torch.no_grad():
        h = end_model._run(tokens, targets)[3]
        reference = end_model.base.model(input_ids=tokens).last_hidden_state

    assert len(end_model.lora) == 0                      # decided == 0 em toda camada: so a base
    assert torch.allclose(end_model.base.model.norm(h), reference, atol=1e-5)


def test_end_mode_probabilities_sum_to_one_and_generation_agrees(end_model, spec):
    randomize_adapters(end_model)
    tokens = torch.arange(spec.vocab)[None]
    targets = random_batch(spec, batch=1, length=spec.vocab, seed=5)[1]
    total = 0.0
    with torch.no_grad():
        for candidate in range(spec.vocab):
            trial = targets.clone()
            trial[0, -1] = candidate
            total += math.exp(-end_model.token_nll(tokens, trial)[0, -1].item())
    assert total == pytest.approx(1.0, abs=1e-4)

    sequence = end_model.generate(random_batch(spec, batch=2, length=5)[0], n_new=3)
    with torch.no_grad():
        z, active, _, _ = end_model._run(sequence[:, :-1], sequence[:, 1:])
    bits = spec.bit_table[sequence[:, 1:]][..., 1:].permute(2, 0, 1)
    sel = slice(4, None)
    assert torch.equal((z > 0).long()[:, :, sel][active[:, :, sel]], bits[:, :, sel][active[:, :, sel]])
