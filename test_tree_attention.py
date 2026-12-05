"""Tests for tree_attention: sorted layout, block metadata and the backends against the dense mask."""
import json
import sys
import types
from typing import NamedTuple

import pytest

torch = pytest.importorskip("torch")

import smol_tree  # noqa: E402
import tree_attention as ta  # noqa: E402
import tree_lm  # noqa: E402


def random_spec(vocab=60, seed=0):
    generator = torch.Generator().manual_seed(seed)
    counts = (torch.randint(0, 50, (vocab,), generator=generator) ** 2).tolist()
    return tree_lm.TreeSpec.from_counts(counts), counts


def random_sequence(counts, batch, length, seed=1):
    generator = torch.Generator().manual_seed(seed)
    weights = torch.tensor([c + 1.0 for c in counts])
    sequence = torch.multinomial(weights, batch * (length + 1), replacement=True, generator=generator)
    sequence = sequence.view(batch, length + 1)
    return sequence[:, :-1], sequence[:, 1:]


def smol_mask(query_node, key_node, restrict=True):
    """The production mask (smol_tree.TreeRunner._mask), called without building a model."""
    return smol_tree.TreeRunner._mask(types.SimpleNamespace(restrict=restrict), query_node, key_node)


def layer_nodes(spec, tokens, targets, layer):
    return spec.anc[targets, layer], spec.anc[tokens, layer]


def block_cells(layout, blocks):
    block_q, block_k = layout.block
    return blocks.repeat_interleave(block_q, 1).repeat_interleave(block_k, 2)


def per_block(layout, cells, reduce):
    block_q, block_k = layout.block
    batch, padded, _ = cells.shape
    view = cells.view(batch, padded // block_q, block_q, padded // block_k, block_k)
    return view.any(dim=4).any(dim=2) if reduce == "any" else view.all(dim=4).all(dim=2)


BLOCKS = [(16, 16), (8, 32), (32, 8), (4, 4), (2, 2)]


# --- layout ---------------------------------------------------------------------------

@pytest.mark.parametrize("block", BLOCKS)
@pytest.mark.parametrize("seed", [0, 1])
def test_layout_mask_equals_the_smol_tree_mask_on_every_layer(block, seed):
    spec, counts = random_spec(seed=seed)
    tokens, targets = random_sequence(counts, batch=3, length=45, seed=seed + 5)
    for layer in range(1, spec.layers + 1):
        query_node, key_node = layer_nodes(spec, tokens, targets, layer)
        layout = ta.TreeLayout(query_node, key_node, block)
        assert torch.equal(layout.original_mask(), smol_mask(query_node, key_node)), layer


@pytest.mark.parametrize("length", [1, 2, 3, 16, 17, 33])
def test_layout_mask_with_arbitrary_query_nodes(length):
    generator = torch.Generator().manual_seed(length)
    query_node = torch.randint(0, 4, (2, length), generator=generator)
    key_node = torch.randint(0, 4, (2, length), generator=generator)
    layout = ta.TreeLayout(query_node, key_node, (4, 8))
    assert torch.equal(layout.original_mask(), smol_mask(query_node, key_node))


def test_a_single_node_gives_plain_causal_attention():
    zeros = torch.zeros(2, 21, dtype=torch.long)
    layout = ta.TreeLayout(zeros, zeros, (8, 8))
    assert torch.equal(layout.original_mask(), torch.tril(torch.ones(21, 21, dtype=torch.bool)).expand(2, -1, -1))
    assert torch.equal(layout.q_order[:, :21], torch.arange(21).expand(2, -1))


def test_orders_are_permutations_with_their_inverses_and_padding_copies_position_zero():
    spec, counts = random_spec()
    tokens, targets = random_sequence(counts, batch=2, length=29)
    layout = ta.TreeLayout(*layer_nodes(spec, tokens, targets, 4), (8, 16))
    assert layout.padded == 32
    for order, inverse in ((layout.q_order, layout.q_inverse), (layout.k_order, layout.k_inverse)):
        assert torch.equal(order[:, :29].sort(dim=1).values, torch.arange(29).expand(2, -1))
        assert torch.equal(order[:, :29].gather(1, inverse), torch.arange(29).expand(2, -1))
        assert (order[:, 29:] == 0).all()
    assert (layout.k_order[:, 0] == 0).all()                  # the always-visible key leads
    assert (layout.lo[:, 29:] == 1).all() and (layout.hi[:, 29:] == 0).all()
    assert layout.lo.dtype == layout.hi.dtype == torch.int32


def test_queries_and_keys_are_grouped_by_node_then_position():
    spec, counts = random_spec()
    tokens, targets = random_sequence(counts, batch=2, length=40)
    query_node, key_node = layer_nodes(spec, tokens, targets, 5)
    layout = ta.TreeLayout(query_node, key_node, (8, 8))
    for nodes, order in ((query_node, layout.q_order[:, :40]), (key_node, layout.k_order[:, 1:40])):
        keys = nodes.gather(1, order) * 1000 + order
        assert (keys[:, 1:] > keys[:, :-1]).all()


@pytest.mark.parametrize("bad", ["shape", "negative", "empty", "block"])
def test_invalid_layouts_are_rejected(bad):
    nodes = torch.zeros(1, 4, dtype=torch.long)
    with pytest.raises(ValueError):
        if bad == "shape":
            ta.TreeLayout(nodes, torch.zeros(1, 5, dtype=torch.long))
        elif bad == "negative":
            ta.TreeLayout(nodes - 1, nodes)
        elif bad == "empty":
            ta.TreeLayout(nodes[:, :0], nodes[:, :0])
        else:
            ta.TreeLayout(nodes, nodes, (1, 4))


# --- blocks ---------------------------------------------------------------------------

def layouts_to_check():
    spec, counts = random_spec(seed=3)
    tokens, targets = random_sequence(counts, batch=2, length=70, seed=9)
    for layer in (1, 2, 4, spec.layers):
        for block in BLOCKS:
            yield ta.TreeLayout(*layer_nodes(spec, tokens, targets, layer), block)


def test_blocks_are_exact_any_visible_cell_is_listed_and_full_blocks_are_all_visible():
    for layout in layouts_to_check():
        visible = layout.sorted_mask()
        assert torch.equal(layout.partial | layout.full, per_block(layout, visible, "any"))
        assert torch.equal(layout.full, per_block(layout, visible, "all"))
        assert not (layout.partial & layout.full).any()


def test_a_block_kernel_sees_exactly_the_mask():
    for layout in layouts_to_check():
        assert torch.equal(layout.kernel_mask(), layout.sorted_mask())


def test_kernel_mask_only_uses_listed_blocks():
    layout = next(iter(layouts_to_check()))
    row, col = (layout.partial | layout.full).nonzero()[-1, 1:].tolist()
    layout.partial[:, row, col] = layout.full[:, row, col] = False     # a kernel that skipped this block
    block_q, block_k = layout.block
    kernel = layout.kernel_mask()
    assert not kernel[:, row * block_q:(row + 1) * block_q, col * block_k:(col + 1) * block_k].any()
    assert not torch.equal(kernel, layout.sorted_mask())


def test_the_block_mask_carries_both_directions():
    for layout in layouts_to_check():
        mask = layout.block_mask
        batch, rows, cols = layout.partial.shape
        assert mask.kv_num_blocks.shape == (batch, 1, rows) and mask.kv_indices.shape == (batch, 1, rows, cols)
        assert mask.kv_num_blocks.dtype == mask.kv_indices.dtype == torch.int32
        assert torch.equal(mask.to_dense()[:, 0].bool(), layout.partial | layout.full)
        for count, index, blocks in ((mask.kv_num_blocks, mask.kv_indices, layout.partial),
                                     (mask.full_kv_num_blocks, mask.full_kv_indices, layout.full),
                                     (mask.q_num_blocks, mask.q_indices, layout.partial.transpose(1, 2)),
                                     (mask.full_q_num_blocks, mask.full_q_indices, layout.full.transpose(1, 2))):
            rebuilt = torch.zeros_like(blocks)
            for b in range(batch):
                for row in range(blocks.shape[1]):
                    rebuilt[b, row, index[b, 0, row, : int(count[b, 0, row])].long()] = True
            assert torch.equal(rebuilt, blocks)
        assert mask.BLOCK_SIZE == layout.block


def test_deep_layers_skip_blocks_in_a_long_skewed_sequence():
    spec, counts = random_spec(vocab=400, seed=2)
    tokens, targets = random_sequence(counts, batch=1, length=512, seed=4)
    fractions = [ta.TreeLayout(*layer_nodes(spec, tokens, targets, layer), (32, 32)).stats()["block_fraction"]
                 for layer in range(1, spec.layers + 1)]
    assert fractions[0] == 1.0                               # the root reads the whole causal context
    assert fractions[-1] < 0.3 and sorted(fractions, reverse=True) == fractions


def test_stats_count_blocks_and_cells_against_brute_force():
    spec, counts = random_spec(seed=6)
    tokens, targets = random_sequence(counts, batch=2, length=37)
    query_node, key_node = layer_nodes(spec, tokens, targets, 3)
    layout = ta.TreeLayout(query_node, key_node, (8, 16))
    stats = layout.stats()
    causal = sum(1 for m in range(0, 37, 8) for n in range(0, 37, 16) if n <= min(m + 8, 37) - 1) * 2
    assert stats["causal_blocks"] == causal
    assert stats["blocks"] == int((layout.partial | layout.full)[:, :5].sum())
    assert stats["cells"] == int(smol_mask(query_node, key_node).sum())
    assert stats["causal_cells"] == 2 * 37 * 38 // 2
    assert stats["block_fraction"] == stats["blocks"] / causal


# --- backends -------------------------------------------------------------------------

def attention_inputs(batch=2, heads=4, kv_heads=2, length=45, d_head=8, dtype=torch.float32, seed=0):
    generator = torch.Generator().manual_seed(seed)
    q = torch.randn(batch, heads, length, d_head, generator=generator, dtype=dtype)
    k = torch.randn(batch, kv_heads, length, d_head, generator=generator, dtype=dtype)
    v = torch.randn(batch, kv_heads, length, d_head, generator=generator, dtype=dtype)
    return q, k, v


@pytest.mark.parametrize("block", [(16, 16), (8, 32)])
def test_emulated_block_kernel_matches_dense_attention_forward_and_backward(block):
    spec, counts = random_spec(seed=1)
    tokens, targets = random_sequence(counts, batch=2, length=45)
    for layer in (1, 3, spec.layers):
        query_node, key_node = layer_nodes(spec, tokens, targets, layer)
        q, k, v = (t.requires_grad_() for t in attention_inputs(seed=layer))
        reference = smol_tree.attend(q, k, v, smol_mask(query_node, key_node), 0.35)
        backend = ta.EmulatedBackend(block)
        out = ta.TreeLayout(query_node, key_node, backend.block, backend).attend(q, k, v, 0.35)
        assert out.shape == reference.shape
        torch.testing.assert_close(out, reference)
        grads = torch.autograd.grad(out.square().sum(), (q, k, v))
        expected = torch.autograd.grad(reference.square().sum(), (q, k, v))
        for got, want in zip(grads, expected):
            torch.testing.assert_close(got, want)


def test_flex_backend_matches_dense_attention_on_cpu():
    spec, counts = random_spec(seed=2)
    tokens, targets = random_sequence(counts, batch=2, length=45)
    q, k, v = attention_inputs()
    for layer in (1, 4, spec.layers):
        query_node, key_node = layer_nodes(spec, tokens, targets, layer)
        backend = ta.FlexBackend(block=(16, 16))
        out = ta.TreeLayout(query_node, key_node, backend.block, backend).attend(q, k, v, 0.35)
        torch.testing.assert_close(out, smol_tree.attend(q, k, v, smol_mask(query_node, key_node), 0.35))


def test_flex_backend_compiles_only_on_cuda_unless_asked():
    backend = ta.FlexBackend()
    assert backend._function(torch.device("cpu")) is ta.flex_attention
    assert ta.FlexBackend(compile=False)._function(torch.device("cuda")) is ta.flex_attention


def test_a_layout_without_backend_refuses_to_attend():
    zeros = torch.zeros(1, 4, dtype=torch.long)
    with pytest.raises(ValueError, match="backend"):
        ta.TreeLayout(zeros, zeros, (2, 2)).attend(*attention_inputs(batch=1, length=4), 1.0)


def test_make_backend_names():
    assert isinstance(ta.make_backend("flex"), ta.FlexBackend)
    assert isinstance(ta.make_backend("fa4", arch=90), ta.HubFlashAttention4)
    assert ta.make_backend("emulate", block=(4, 4)).block == (4, 4)
    with pytest.raises(ValueError, match="desconhecido"):
        ta.make_backend("sdpa")


# --- FlashAttention-4 from the Kernel Hub, with a stand-in module ----------------------

class BlockSparseTensorsTorch(NamedTuple):
    """Same fields as flash_attn4.block_sparsity.BlockSparseTensorsTorch (kernels-community, version 2)."""
    mask_block_cnt: torch.Tensor
    mask_block_idx: torch.Tensor
    full_block_cnt: torch.Tensor | None = None
    full_block_idx: torch.Tensor | None = None
    cu_total_m_blocks: torch.Tensor | None = None
    cu_block_idx_offsets: torch.Tensor | None = None
    block_size: tuple | None = None
    dq_write_order: torch.Tensor | None = None
    dq_write_order_full: torch.Tensor | None = None
    spt: bool | None = None


def blocks_of(count, index, rows, cols):
    blocks = torch.zeros(count.shape[0], rows, cols, dtype=torch.bool)
    for b in range(count.shape[0]):
        for row in range(rows):
            blocks[b, row, index[b, 0, row, : int(count[b, 0, row])].long()] = True
    return blocks


class FakeFlashAttention4:
    """Stand-in for get_kernel("kernels-community/flash-attn4", version=2).

    Checks the call contract of flash_attn_func (layout, dtypes, int32 metadata, aux tensors) and
    computes what the kernel computes with those metadata: full blocks whole, partial blocks
    through the mask that aux_tensors = [lo, hi] encode."""

    def __init__(self, block):
        self.block = block
        self.calls = 0
        self.block_sparsity = types.SimpleNamespace(BlockSparseTensorsTorch=BlockSparseTensorsTorch)

    def flash_attn_func(self, q, k, v, softmax_scale=None, causal=False, mask_mod=None, aux_tensors=None,
                        block_sparse_tensors=None, block_sparse_tensors_bwd=None, **unexpected):
        assert not unexpected and not causal and mask_mod is not None
        self.calls += 1
        batch, padded, heads, d_head = q.shape
        assert k.shape == v.shape == (batch, padded, k.shape[2], d_head) and heads % k.shape[2] == 0
        assert q.dtype == k.dtype == v.dtype and q.dtype in (torch.float16, torch.bfloat16)
        assert all(t.is_contiguous() for t in (q, k, v))
        lo, hi = aux_tensors
        for aux in (lo, hi):
            assert aux.dtype == torch.int32 and aux.shape == (batch, padded) and aux.__leading_dim__ == 1
            assert aux.stride(1) == 1
        forward, backward = block_sparse_tensors, block_sparse_tensors_bwd
        assert forward.block_size == backward.block_size == self.block
        block_q, block_k = self.block
        rows, cols = padded // block_q, padded // block_k
        for tensors, shape in ((forward, (rows, cols)), (backward, (cols, rows))):
            for tensor in tensors[:4]:
                assert tensor.dtype == torch.int32
            assert tensors.mask_block_cnt.shape == (batch, 1, shape[0])
            assert tensors.mask_block_idx.shape == (batch, 1, *shape)
        partial = blocks_of(forward.mask_block_cnt, forward.mask_block_idx, rows, cols)
        full = blocks_of(forward.full_block_cnt, forward.full_block_idx, rows, cols)
        assert torch.equal(blocks_of(backward.mask_block_cnt, backward.mask_block_idx, cols, rows),
                           partial.transpose(1, 2))
        assert torch.equal(blocks_of(backward.full_block_cnt, backward.full_block_idx, cols, rows),
                           full.transpose(1, 2))

        def cells(blocks):
            return blocks.repeat_interleave(block_q, 1).repeat_interleave(block_k, 2)

        key = torch.arange(padded)
        visible = ((key >= lo[..., None]) & (key <= hi[..., None])) | (key == 0)
        allowed = cells(full) | (cells(partial) & visible)
        out = ta.masked_attention(*(t.transpose(1, 2).float() for t in (q, k, v)), allowed, softmax_scale)
        return out.transpose(1, 2).to(q.dtype), None


@pytest.mark.parametrize("arch, block", [(80, (128, 64)), (86, (128, 64)), (89, (128, 64)), (90, (128, 128)),
                                         (100, (256, 128)), (103, (256, 128)), (110, (256, 128)), (120, (128, 128))])
def test_fa4_block_size_follows_the_architecture(arch, block):
    assert ta.HubFlashAttention4(kernel=object(), arch=arch).block == block


@pytest.mark.parametrize("arch", [90, 100])
def test_fa4_backend_contract_and_result_with_a_stand_in_kernel(arch):
    spec, counts = random_spec(seed=4)
    backend = ta.HubFlashAttention4(arch=arch, mask_mod=object())
    backend.kernel = FakeFlashAttention4(backend.block)
    tokens, targets = random_sequence(counts, batch=2, length=300)
    for layer in (1, 3, spec.layers):
        query_node, key_node = layer_nodes(spec, tokens, targets, layer)
        q, k, v = (t.requires_grad_() for t in attention_inputs(length=300, dtype=torch.bfloat16, seed=layer))
        layout = ta.TreeLayout(query_node, key_node, backend.block, backend)
        out = layout.attend(q, k, v, 0.35)
        reference = smol_tree.attend(*(t.float() for t in (q, k, v)), smol_mask(query_node, key_node), 0.35)
        torch.testing.assert_close(out.float(), reference, atol=2e-2, rtol=2e-2)
        grads = torch.autograd.grad(out.float().square().sum(), (q, k, v))
        expected = torch.autograd.grad(reference.square().sum(), (q, k, v))
        for got, want in zip(grads, expected):
            torch.testing.assert_close(got.float(), want.float(), atol=5e-2, rtol=5e-2)
    assert backend.kernel.calls == 3


def test_fa4_backend_refuses_fp32_and_a_layout_with_other_blocks():
    backend = ta.HubFlashAttention4(kernel=FakeFlashAttention4((128, 128)), arch=90, mask_mod=object())
    zeros = torch.zeros(1, 8, dtype=torch.long)
    with pytest.raises(ValueError, match="bfloat16"):
        ta.TreeLayout(zeros, zeros, (128, 128), backend).attend(*attention_inputs(batch=1, length=8), 1.0)
    with pytest.raises(ValueError, match="blocos"):
        ta.TreeLayout(zeros, zeros, (64, 64), backend).attend(
            *attention_inputs(batch=1, length=8, dtype=torch.bfloat16), 1.0)


def test_fa4_on_sm8x_runs_forward_only_and_refuses_sm12x():
    zeros = torch.zeros(1, 8, dtype=torch.long)
    inputs = [t.requires_grad_() for t in attention_inputs(batch=1, length=8, dtype=torch.bfloat16)]
    ampere = ta.HubFlashAttention4(kernel=FakeFlashAttention4((128, 64)), arch=86, mask_mod=object())
    layout = ta.TreeLayout(zeros, zeros, ampere.block, ampere)
    with pytest.raises(ValueError, match="so tem forward"):
        layout.attend(*inputs, 1.0)
    with torch.no_grad():
        assert layout.attend(*inputs, 1.0).shape == (1, 8, 32)
    blackwell_consumer = ta.HubFlashAttention4(kernel=FakeFlashAttention4((128, 128)), arch=120, mask_mod=object())
    with pytest.raises(ValueError, match="SM12x"), torch.no_grad():
        ta.TreeLayout(zeros, zeros, (128, 128), blackwell_consumer).attend(*inputs, 1.0)


def test_fa4_kernel_is_loaded_from_the_hub_with_the_pinned_version(monkeypatch):
    calls = []
    fake = types.ModuleType("kernels")
    fake.get_kernel = lambda repo_id, version=None: calls.append((repo_id, version)) or "modulo"
    monkeypatch.setitem(sys.modules, "kernels", fake)
    backend = ta.HubFlashAttention4(arch=90)
    assert backend.load() == "modulo" and backend.load() == "modulo"
    assert calls == [("kernels-community/flash-attn4", 2)]


def test_cute_mask_needs_cutlass():
    pytest.importorskip("cutlass")
    kernel = types.SimpleNamespace(utils=types.SimpleNamespace(scalar_to_ssa=lambda value, dtype: value))
    assert callable(ta.cute_tree_mask(kernel))


# --- SmolTreeFull -----------------------------------------------------------------------

def tiny_model(spec, extra_layers=0, restrict=True):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.SmolLM3Config(
        vocab_size=spec.vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=spec.layers + extra_layers,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128, no_rope_layer_interval=4,
        tie_word_embeddings=True, pad_token_id=0, bos_token_id=None, eos_token_id=None)
    base = transformers.SmolLM3ForCausalLM(config).eval()
    model = smol_tree.SmolTreeFull.from_base(base, spec, restrict=restrict)
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for layer in model.layers:
            for linear in (layer.q, layer.k, layer.v, layer.o, layer.gate, layer.up, layer.down):
                if linear.weight.shape[0] == 2:
                    linear.weight[1].add_(torch.randn(linear.weight[1].shape, generator=generator) * 0.05)
        model.node_weight.copy_(torch.randn(model.node_weight.shape, generator=generator) * 0.5)
    return model


def loss_and_grads(model, tokens, targets):
    model.zero_grad()
    loss = model.loss(tokens, targets)
    loss.backward()
    return loss.detach(), [p.grad.clone() for p in model.parameters() if p.grad is not None]


@pytest.mark.parametrize("extra_layers, restrict, checkpointing", [(0, True, False), (3, True, True), (0, False, False)])
def test_model_with_emulated_blocks_matches_the_dense_mask(extra_layers, restrict, checkpointing):
    spec, counts = random_spec(vocab=24, seed=5)
    model = tiny_model(spec, extra_layers, restrict)
    model.grad_checkpoint = checkpointing
    tokens, targets = random_sequence(counts, batch=2, length=21)
    dense_loss, dense_grads = loss_and_grads(model, tokens, targets)
    model.set_attention("emulate", block=(4, 8))
    loss, grads = loss_and_grads(model, tokens, targets)
    torch.testing.assert_close(loss, dense_loss)
    assert len(grads) == len(dense_grads)
    for got, want in zip(grads, dense_grads):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)


def test_model_with_flex_matches_dense_in_eval_and_generation():
    spec, counts = random_spec(vocab=24, seed=5)
    model = tiny_model(spec, 2)
    tokens, targets = random_sequence(counts, batch=2, length=21)
    with torch.no_grad():
        dense = model.token_nll(tokens, targets)
        generated = model.generate(tokens[:, :5], 4)
        model.set_attention("flex", block=(8, 8))
        torch.testing.assert_close(model.token_nll(tokens, targets), dense)
        assert torch.equal(model.generate(tokens[:, :5], 4), generated)
        model.set_attention("dense")
        assert model.attention_backend is None
        torch.testing.assert_close(model.token_nll(tokens, targets), dense)


def test_layers_with_the_same_decided_bits_share_one_layout(monkeypatch):
    spec, counts = random_spec(vocab=24, seed=5)
    model = tiny_model(spec, 3)
    model.set_attention("emulate", block=(4, 4))
    built = []
    original = ta.TreeLayout.__init__

    def counting(self, *args, **kwargs):
        built.append(1)
        original(self, *args, **kwargs)

    monkeypatch.setattr(ta.TreeLayout, "__init__", counting)
    tokens, targets = random_sequence(counts, batch=1, length=9)
    with torch.no_grad():
        model.token_nll(tokens, targets)
    assert len(built) == len(set(model.schedule.decided[1:])) < model.n_layers


def test_unknown_attention_backend_is_rejected():
    spec, _ = random_spec(vocab=24, seed=5)
    with pytest.raises(ValueError, match="desconhecido"):
        tiny_model(spec).set_attention("xformers")


# --- command line ---------------------------------------------------------------------

def write_tree(tmp_path, counts):
    import build_tree

    path = tmp_path / "tree.json"
    path.write_text(json.dumps(build_tree.build(counts)))
    return path


def run_cli(*args):
    return ta.main([str(a) for a in args])


def test_cli_reports_block_fraction_per_layer(tmp_path, capsys):
    _, counts = random_spec(vocab=120, seed=8)
    tree = write_tree(tmp_path, counts)
    assert run_cli("--tree", tree, "--seq-len", 96, "--block", 16, 16, "--batch", 2) == 0
    report = json.loads(capsys.readouterr().out)
    spec = tree_lm.TreeSpec.from_counts(counts)
    assert report["depth"] == spec.layers == len(report["layers"])
    assert report["source"].startswith("simulacao")
    assert report["layers"][0]["block_fraction"] == 1.0
    assert 0 < report["block_fraction"] < 1
    total = sum(layer["blocks"] for layer in report["layers"]) / sum(layer["causal_blocks"] for layer in report["layers"])
    assert report["block_fraction"] == round(total, 4)


def test_cli_uses_given_ids(tmp_path, capsys):
    _, counts = random_spec(vocab=120, seed=8)
    tree = write_tree(tmp_path, counts)
    ids = tmp_path / "ids.txt"
    sequence = [i % 120 for i in range(0, 7 * 41, 7)]
    ids.write_text(" ".join(map(str, sequence)))
    assert run_cli("--tree", tree, "--ids", ids, "--seq-len", 40, "--block", 8, 8) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["source"] == f"IDs de {ids}"
    spec = tree_lm.TreeSpec.from_counts(counts)
    tokens, targets = torch.tensor([sequence[:-1]]), torch.tensor([sequence[1:]])
    layout = ta.TreeLayout(*layer_nodes(spec, tokens, targets, 2), (8, 8))
    assert report["layers"][1]["blocks"] == layout.stats()["blocks"]


@pytest.mark.parametrize("extra, message", [(["--seq-len", "1"], "seq-len"), (["--bench"], "CUDA"),
                                            (["--seq-len", "5000", "--ids", "IDS"], "precisa de"),
                                            (["--seq-len", "3", "--ids", "BIG"], "fora do vocabulario")])
def test_cli_errors_exit_with_two(tmp_path, capsys, extra, message):
    if torch.cuda.is_available() and "--bench" in extra:
        pytest.skip("CUDA presente")
    _, counts = random_spec(vocab=30, seed=8)
    tree = write_tree(tmp_path, counts)
    (tmp_path / "ids.txt").write_text("1 2 3 4 5")
    (tmp_path / "big.txt").write_text("1 2 3 999")
    extra = [str(tmp_path / "ids.txt") if a == "IDS" else str(tmp_path / "big.txt") if a == "BIG" else a
             for a in extra]
    with pytest.raises(SystemExit) as excinfo:
        run_cli("--tree", tree, *extra)
    assert excinfo.value.code == 2
    assert message in capsys.readouterr().err
