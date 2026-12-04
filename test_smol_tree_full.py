"""Tests for SmolTreeFull: native, fully trainable model (two real modules per layer, no LoRA)."""
import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import smol_tree  # noqa: E402
import tree_lm  # noqa: E402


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


def perturb(model: smol_tree.SmolTreeFull, scale: float = 0.05) -> None:
    """Separa os dois modulos e da forca a cabeca, para os testes enxergarem os caminhos."""
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for layer in model.layers:
            for linear in (layer.q, layer.k, layer.v, layer.o, layer.gate, layer.up, layer.down):
                if linear.weight.shape[0] == 2:
                    linear.weight[1].add_(torch.randn(linear.weight[1].shape, generator=generator) * scale)
        model.node_weight.copy_(torch.randn(model.node_weight.shape, generator=generator) * 0.5)


@pytest.fixture
def counts():
    return random_counts(24)


@pytest.fixture
def spec(counts):
    return tree_lm.TreeSpec.from_counts(counts)


@pytest.fixture
def identity_model(spec):
    return smol_tree.SmolTreeFull.from_base(make_base(spec.vocab, spec.layers), spec)


@pytest.fixture
def scheduled_model(spec):
    return smol_tree.SmolTreeFull.from_base(make_base(spec.vocab, spec.layers + 3), spec)


def random_batch(spec, batch: int = 2, length: int = 10, seed: int = 1):
    generator = torch.Generator().manual_seed(seed)
    return (torch.randint(0, spec.vocab, (batch, length), generator=generator),
            torch.randint(0, spec.vocab, (batch, length), generator=generator))


# --- equivalencia -------------------------------------------------------------------------

def test_from_base_matches_the_base_model_without_restriction(spec):
    base = make_base(spec.vocab, spec.layers + 3)
    model = smol_tree.SmolTreeFull.from_base(base, spec, restrict=False)
    tokens, targets = random_batch(spec)
    with torch.no_grad():
        h = model._run(tokens, targets)[3]
        reference = base.model(input_ids=tokens).last_hidden_state

    assert torch.allclose(base.model.norm(h), reference, atol=1e-5)


LORA_TO_NATIVE = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "o",
                  "gate_proj": "gate", "up_proj": "up", "down_proj": "down"}


def merge_adapter_into_full(adapter, full) -> None:
    """Soma o delta LoRA de cada modulo ao peso do modulo nativo correspondente."""
    with torch.no_grad():
        for key, lora in adapter.lora.items():
            index, name = key.split("_", 1)
            getattr(full.layers[int(index)], LORA_TO_NATIVE[name]).weight.add_(torch.matmul(lora.a, lora.b) * lora.scale)


@pytest.mark.parametrize("extra_layers", [0, 3])
def test_matches_the_adapter_implementation_under_restriction(spec, extra_layers):
    base = make_base(spec.vocab, spec.layers + extra_layers)
    adapter = smol_tree.SmolTree(base, spec, rank=4)
    full = smol_tree.SmolTreeFull.from_base(base, spec)
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for lora in adapter.lora.values():            # modulos 0 e 1 diferentes entre si
            lora.b.copy_(torch.randn(lora.b.shape, generator=generator) * 0.2)
        adapter.node_weight.copy_(torch.randn(adapter.node_weight.shape, generator=generator))
        full.node_weight.copy_(adapter.node_weight)
    merge_adapter_into_full(adapter, full)
    tokens, targets = random_batch(spec)
    with torch.no_grad():
        z_a, active_a, _, h_a = adapter._run(tokens, targets)
        z_f, active_f, _, h_f = full._run(tokens, targets)

    assert torch.equal(active_a, active_f)
    # W x + (x A) B e x (W + A B) diferem so por arredondamento (acumulado em varias camadas)
    assert torch.allclose(h_a, h_f, atol=2e-3) and torch.allclose(z_a * active_a, z_f * active_f, atol=2e-3)


# --- estrutura: nada congelado, nada de LoRA -------------------------------------------------

def test_every_parameter_is_trainable_and_modules_start_as_copies(scheduled_model):
    names = [name for name, _ in scheduled_model.named_parameters()]

    assert all(p.requires_grad for p in scheduled_model.parameters())
    assert not any("lora" in name for name in names)
    for index, layer in enumerate(scheduled_model.layers):
        expected = 1 if scheduled_model.schedule.decided[index + 1] == 0 else 2
        for linear in (layer.q, layer.k, layer.v, layer.o, layer.gate, layer.up, layer.down):
            assert linear.weight.shape[0] == expected
            if expected == 2:
                assert torch.equal(linear.weight[0], linear.weight[1])      # copias do mesmo peso pre-treinado


def test_modules_diverge_after_a_training_step(identity_model, spec):
    tokens, targets = random_batch(spec, batch=4, length=16)
    with torch.no_grad():                             # com a cabeca zerada nenhum gradiente chega ao backbone
        identity_model.node_weight.normal_(0, 0.5)
    optimizer = torch.optim.Adam(identity_model.parameters(), lr=1e-2)
    identity_model.loss(tokens, targets).backward()
    layer = identity_model.layers[1]          # camada do meio: todo token tem um bit decidido antes dela

    assert layer.q.weight.grad[0].abs().sum() > 0 and layer.q.weight.grad[1].abs().sum() > 0
    optimizer.step()
    assert not torch.equal(layer.q.weight[0], layer.q.weight[1])


def test_native_layers_follow_the_config_nope_pattern(spec):
    base = make_base(spec.vocab, spec.layers + 3)
    model = smol_tree.SmolTreeFull(base.config, spec)

    assert [layer.use_rope for layer in model.layers] == [bool(x) for x in base.config.no_rope_layers]


# --- invariantes ------------------------------------------------------------------------------

@pytest.mark.parametrize("fixture", ["identity_model", "scheduled_model"])
def test_probabilities_over_the_vocabulary_sum_to_one(fixture, request, spec):
    model = request.getfixturevalue(fixture)
    perturb(model)
    tokens = torch.arange(spec.vocab)[None]
    targets = random_batch(spec, batch=1, length=spec.vocab, seed=5)[1]
    total = 0.0
    with torch.no_grad():
        for candidate in range(spec.vocab):
            trial = targets.clone()
            trial[0, -1] = candidate
            total += math.exp(-model.token_nll(tokens, trial)[0, -1].item())

    assert total == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("fixture", ["identity_model", "scheduled_model"])
def test_bit_logits_ignore_the_target_bits_they_predict(fixture, request, spec):
    model = request.getfixturevalue(fixture)
    perturb(model)
    tokens = torch.arange(spec.vocab)[None]
    targets = random_batch(spec, batch=1, length=spec.vocab, seed=5)[1]
    position, codes = spec.vocab - 1, spec.codes
    with torch.no_grad():
        for level in range(1, spec.layers + 1):
            pairs = [(a, b) for a in range(spec.vocab) for b in range(spec.vocab)
                     if a < b and len(codes[a]) >= level and len(codes[b]) >= level
                     and codes[a][:level - 1] == codes[b][:level - 1] and codes[a][level - 1] != codes[b][level - 1]]
            outputs = []
            for candidate in pairs[0]:
                trial = targets.clone()
                trial[0, position] = candidate
                outputs.append(model._run(tokens, trial)[0])
            assert torch.allclose(outputs[0][:level, 0, position], outputs[1][:level, 0, position], atol=1e-5)


def test_logits_are_causal_in_inputs_and_targets(identity_model, spec):
    perturb(identity_model)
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
    perturb(model)
    prompt = random_batch(spec, batch=2, length=5)[0]
    sequence = model.generate(prompt, n_new=3)
    with torch.no_grad():
        z, active, _, _ = model._run(sequence[:, :-1], sequence[:, 1:])
    bits = spec.bit_table[sequence[:, 1:]][..., 1:].permute(2, 0, 1)
    generated = slice(prompt.shape[1] - 1, None)

    assert sequence.shape == (2, 8) and int(sequence.min()) >= 0
    assert torch.equal((z > 0).long()[:, :, generated][active[:, :, generated]],
                       bits[:, :, generated][active[:, :, generated]])


# --- treino --------------------------------------------------------------------------------------

def test_gradient_checkpointing_gives_the_same_gradients(scheduled_model, spec):
    perturb(scheduled_model)
    tokens, targets = random_batch(spec)
    grads = []
    for flag in (False, True):
        scheduled_model.grad_checkpoint = flag
        scheduled_model.zero_grad()
        scheduled_model.loss(tokens, targets).backward()
        grads.append([scheduled_model.node_weight.grad.clone(), scheduled_model.layers[-1].q.weight.grad.clone(),
                      scheduled_model.embed.weight.grad.clone()])

    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(*grads))


def test_prior_init_starts_at_the_unigram_prior(spec, counts, identity_model):
    identity_model.init_prior(counts)
    nll = identity_model.prior_nll(torch.arange(spec.vocab)[None])[0]
    weights = torch.tensor([max(c, 1) for c in counts], dtype=torch.float64)

    assert torch.allclose(nll, -torch.log(weights / weights.sum()).float(), atol=1e-4)
    assert identity_model.node_weight.abs().sum() == 0


def test_full_training_reduces_the_loss(spec, counts):
    model = smol_tree.SmolTreeFull.from_base(make_base(spec.vocab, spec.layers + 2), spec)
    model.init_head(counts)
    sequence = random_batch(spec, batch=4, length=13, seed=3)[0]
    tokens, targets = sequence[:, :-1], sequence[:, 1:]
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = model.loss(tokens, targets).item()
    for _ in range(40):
        optimizer.zero_grad()
        loss = model.loss(tokens, targets)
        loss.backward()
        optimizer.step()

    assert loss.item() < 0.8 * first


# --- a profundidade vem da arvore, nao da base -------------------------------------------------

def test_layer_map_picks_evenly_spaced_layers_and_repeats_when_growing():
    assert smol_tree.layer_map(6, 6) == [0, 1, 2, 3, 4, 5]
    shrink = smol_tree.layer_map(8, 5)
    assert shrink[0] == 0 and shrink[-1] == 7 and shrink == sorted(set(shrink))
    grow = smol_tree.layer_map(4, 7)
    assert grow[0] == 0 and grow[-1] == 3 and grow == sorted(grow) and set(grow) == {0, 1, 2, 3}


def test_config_for_layers_recomputes_the_nope_pattern(spec):
    config = make_base(spec.vocab, 8).config
    new = smol_tree.config_for_layers(config, 5)

    assert new.num_hidden_layers == 5 and new.no_rope_layers == [1, 1, 1, 0, 1] and len(new.layer_types) == 5
    assert smol_tree.config_for_layers(config, 8) is config


def test_depth_reduced_model_matches_a_base_made_of_the_selected_layers(spec):
    big = make_base(spec.vocab, spec.layers + 4)
    n_base, depth = spec.layers + 4, spec.layers
    mapping = [round(i * (n_base - 1) / (depth - 1)) for i in range(depth)]      # formula independente do codigo
    small = make_base(spec.vocab, spec.layers, seed=1)
    with torch.no_grad():
        small.model.embed_tokens.weight.copy_(big.model.embed_tokens.weight)
        small.model.norm.weight.copy_(big.model.norm.weight)
        for index, source in enumerate(mapping):
            small.model.layers[index].load_state_dict(big.model.layers[source].state_dict())
            small.model.layers[index].self_attn.use_rope = big.model.layers[source].self_attn.use_rope
    model = smol_tree.SmolTreeFull.from_base(big, spec, restrict=False, n_layers=spec.layers)
    tokens, targets = random_batch(spec)
    with torch.no_grad():
        h = model._run(tokens, targets)[3]
        reference = small.model(input_ids=tokens).last_hidden_state

    assert len(model.layers) == model.n_layers == spec.layers and model.layer_map == mapping
    assert torch.allclose(small.model.norm(h), reference, atol=1e-5)


def test_from_scratch_config_is_resized_to_the_tree_depth(spec):
    base = make_base(spec.vocab, spec.layers + 4)
    model = smol_tree.SmolTreeFull(smol_tree.config_for_layers(base.config, spec.layers), spec)

    assert model.n_layers == spec.layers and len(model.layers) == spec.layers
