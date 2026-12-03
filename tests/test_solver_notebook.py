import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


NOTEBOOK = Path(__file__).resolve().parents[1] / "solver.ipynb"


@pytest.fixture
def notebook_run(monkeypatch, tmp_path):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in notebook["cells"]]
    setup = next(source for source in sources if "def solver_run_options(" in source)
    helper = next(
        node for node in ast.parse(setup).body
        if isinstance(node, ast.FunctionDef) and node.name == "solver_run_options"
    )
    namespace = {"os": os, "Path": Path, "np": np}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    monkeypatch.chdir(tmp_path)
    for variable in ("SPECTRAL_COLD_START", "SPECTRAL_RESUME", "SPECTRAL_WORKERS"):
        monkeypatch.delenv(variable, raising=False)
    return namespace, sources


@pytest.mark.parametrize("b", [2, 3, 4])
def test_reconstruction_cell_cold_starts_independently(notebook_run, b):
    namespace, sources = notebook_run
    directory = Path(f".spectral-checkpoints-b{b}-discovery")
    directory.mkdir()
    old_files = [
        "screen-000.json", "screen-000.npz",
        "start-000-presolve.json", "start-000-presolve.npz",
        "start-000-resolution-2.json", "start-000-resolution-2.npz",
        "start-001-failure.json",
    ]
    for name in old_files:
        (directory / name).write_text("old")
    notes = directory / "notes.txt"
    notes.write_text("keep")
    other_directory = Path(".spectral-checkpoints-b99-discovery")
    other_directory.mkdir()
    other_checkpoint = other_directory / "screen-000.json"
    other_checkpoint.write_text("keep")
    new_checkpoint = directory / "start-002-presolve.json"
    calls = []

    def reconstruct(**options):
        assert all(not (directory / name).exists() for name in old_files)
        assert options["resume"] is True
        assert options["checkpoint_dir"] == str(directory)
        assert options["parallel_workers"] is None
        assert options["b"] == b
        assert options["optimizer"] == "discovery"
        assert "initial_omega" not in options
        if b == 3:
            assert options["final_stage_restarts"] is None
        new_checkpoint.write_text("new")
        calls.append(options)
        return SimpleNamespace(
            omega=object(), sigmas=np.ones(3), J=0.0,
            relative_eigenvalue_spread=0.0, boundary_sphere_error=0.0,
            objective_components={}, metric_eigenvalues=np.ones(3),
        )

    namespace["reconstruct_free_boundary_surface"] = reconstruct
    namespace["plot_free_boundary_surface"] = lambda *args, **kwargs: None
    source = next(source for source in sources if f"b{b}_run_options =" in source)
    exec(compile(source, str(NOTEBOOK), "exec"), namespace)

    assert len(calls) == 1
    assert new_checkpoint.read_text() == "new"
    assert notes.read_text() == "keep"
    assert other_checkpoint.read_text() == "keep"
    if b == 2:
        assert namespace["annulus"] is namespace["catenoid"].omega


def test_notebook_can_resume_without_clearing_checkpoints(notebook_run, monkeypatch):
    namespace, _ = notebook_run
    directory = Path(".spectral-checkpoints-b4-discovery")
    directory.mkdir()
    checkpoint = directory / "start-000-resolution-2.npz"
    checkpoint.write_bytes(b"saved")
    monkeypatch.setenv("SPECTRAL_COLD_START", "0")
    monkeypatch.setenv("SPECTRAL_WORKERS", "3")

    options = namespace["solver_run_options"](4)

    assert checkpoint.read_bytes() == b"saved"
    assert options["resume"] is True
    assert options["parallel_workers"] == 3
    namespace["solver_run_options"](4, cold_start=True)
    assert not checkpoint.exists()


def test_notebook_cold_start_and_resume_are_independent(notebook_run, monkeypatch):
    namespace, _ = notebook_run
    directory = Path(".spectral-checkpoints-b2-discovery")
    directory.mkdir()
    checkpoint = directory / "screen-000.json"
    checkpoint.write_text("saved")
    monkeypatch.setenv("SPECTRAL_RESUME", "0")

    options = namespace["solver_run_options"](2, cold_start=False)
    assert checkpoint.read_text() == "saved"
    assert options["resume"] is False

    options = namespace["solver_run_options"](2)
    assert not checkpoint.exists()
    assert options["resume"] is False
