"""Tests for tools/: the mutation lists still apply to the code, and the Zipf simulation reproduces the README."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


executar = load("executar", ROOT / "tools" / "mutacao" / "executar.py")


@pytest.mark.parametrize("lista", executar.LISTS)
def test_every_mutant_still_applies_and_compiles(lista, capsys):
    assert executar.main([lista, "--checar"]) == 0
    assert " 0 invalidos" in capsys.readouterr().out


@pytest.mark.parametrize("lista", executar.LISTS)
def test_every_mutated_file_has_existing_tests_and_names_are_unique(lista):
    module = load(f"mutantes_{lista}", ROOT / "tools" / "mutacao" / f"mutantes_{lista}.py")
    names = [name for _, name, _, _ in module.MUTANTES]
    assert len(names) == len(set(names))
    assert set(module.EQUIVALENTES) <= set(names)
    for path, _, old, new in module.MUTANTES:
        assert old != new
        assert all((ROOT / test).is_file() for test in module.TESTES[path])


def test_unknown_mutant_name_is_rejected(capsys):
    with pytest.raises(SystemExit) as excinfo:
        executar.main(["count_shards", "nao existe"])
    assert excinfo.value.code == 2
    assert "desconhecido" in capsys.readouterr().err


def test_zipf_simulation_reproduces_the_numbers_in_the_readme(capsys):
    pytest.importorskip("torch")
    simulacao = load("simulacao_zipf", ROOT / "tools" / "simulacao_zipf.py")
    assert simulacao.main([]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["depth"] == 20 and report["block_fraction"] == 0.2376
    first, last = report["layers"][0], report["layers"][-1]
    assert first["blocks"] == first["causal_blocks"] == 528
    assert (last["blocks"], last["causal_blocks"]) == (71, 528)
    assert all(layer["blocks_in_original_order"] == 528 for layer in report["layers"])
    saved = json.loads((ROOT / "tools" / "resultados" / "simulacao_zipf.json").read_text())
    assert saved == report
