"""Tests for copy_task: batch construction, dense baseline, parameter matching, metrics and the CLI."""
import argparse
import json
import math

import pytest

torch = pytest.importorskip("torch")

import copy_task  # noqa: E402


def options(**overrides) -> argparse.Namespace:
    values = dict(vocab=16, zipf=False, m=4, d_model=16, heads=4, seed=0)
    values.update(overrides)
    return argparse.Namespace(**values)


def test_make_batch_second_half_copies_the_first():
    tokens, targets = copy_task.make_batch(8, 5, 20, torch.Generator().manual_seed(0))
    sequence = torch.cat([tokens, targets[:, -1:]], dim=1)

    assert sequence.shape == (8, 10)
    assert torch.equal(sequence[:, :5], sequence[:, 5:])
    assert torch.equal(targets, sequence[:, 1:])


def test_zipf_probabilities_are_normalized_and_prefer_frequent_tokens():
    probs = copy_task.zipf_probs(50)
    tokens, _ = copy_task.make_batch(64, 16, 50, torch.Generator().manual_seed(0), probs)
    frequency = torch.bincount(tokens.flatten(), minlength=50)

    assert probs.sum().item() == pytest.approx(1.0, abs=1e-6)
    assert frequency[0] > frequency[49]
    assert frequency[0] / tokens.numel() > 0.1


def test_dense_baseline_is_causal():
    torch.manual_seed(0)
    model = copy_task.DenseLM(vocab=16, d_model=16, layers=2, heads=4, max_len=12)
    tokens = torch.randint(0, 16, (2, 10))
    other = tokens.clone()
    other[:, 6:] = (other[:, 6:] + 1) % 16

    assert torch.allclose(model(tokens)[:, :6], model(other)[:, :6], atol=1e-6)


def test_dense_baseline_matches_the_tree_parameters():
    args = options(d_model=32)
    tree, layers = copy_task.build("tree", args)
    dense, dense_layers = copy_task.build("dense", args)
    narrow, _ = copy_task.build("dense-same-width", args)

    assert layers == dense_layers == 4                       # V=16 uniforme: arvore completa de profundidade 4
    target = copy_task.count_parameters(tree)
    assert abs(copy_task.count_parameters(dense) - target) / target < 0.1
    assert copy_task.count_parameters(narrow) < target


def test_untrained_tree_is_near_chance_on_the_copy_positions():
    model, _ = copy_task.build("tree", options())
    tokens, targets = copy_task.make_batch(64, 4, 16, torch.Generator().manual_seed(1))
    loss, accuracy = copy_task.copy_metrics(model, "tree", tokens, targets, 4)

    assert abs(loss - math.log(16)) < 0.2
    assert accuracy < 0.3


@pytest.mark.parametrize("kind", copy_task.KINDS)
def test_cli_runs_every_kind(kind, capsys):
    code = copy_task.main(["-k", kind, "--vocab", "16", "--m", "4", "--d-model", "16", "--steps", "3",
                           "--eval-every", "3", "--warmup", "1", "--batch", "4"])
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]

    assert code == 0
    assert lines[0]["kind"] == kind and lines[0]["layers"] == 4 and lines[0]["params"] > 0
    assert lines[-1]["step"] == 3 and 0.0 <= lines[-1]["copy_acc"] <= 1.0


@pytest.mark.parametrize("kind", copy_task.KINDS)
def test_last_evaluation_reports_greedy_generation_accuracy(kind, capsys):
    copy_task.main(["-k", kind, "--vocab", "16", "--m", "4", "--d-model", "16", "--steps", "4",
                    "--eval-every", "2", "--warmup", "1", "--batch", "4"])
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    evaluations = [line for line in lines if "step" in line]

    assert [line["step"] for line in evaluations] == [2, 4]
    assert "gen_copy_acc" not in evaluations[0]
    assert 0.0 <= evaluations[-1]["gen_copy_acc"] <= 1.0
    assert lines[-1] is evaluations[-1] or lines[-1] == evaluations[-1]    # nenhuma linha extra depois
