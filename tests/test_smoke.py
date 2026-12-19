"""CPU smoke tests: the installed dependency set still imports, trains and simulates.

These exist so Dependabot updates can be merged on green CI. They use randomly
initialised, tiny models and no downloaded checkpoints; they check that the
dependencies still work together, not model quality.
"""

from __future__ import annotations

import dataclasses
import importlib
import os
import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]

# Blender/USD tooling runs inside Blender's own Python (bpy, bmesh, pxr), and
# deploy/ needs the hardware-only `deploy` extra, so neither is importable from
# the base install.
SKIP_PREFIXES = ("abc_sim.rendering.blender", "deploy")
ENTRYPOINTS = ("train", "eval_policy", "prepare", "viz_episode", "viz_policy")


def _modules():
    names: list[str] = list(ENTRYPOINTS)
    for package in ("abc_minimal", "abc_sim"):
        names.append(package)
        module = importlib.import_module(package)
        for info in pkgutil.walk_packages(module.__path__, package + "."):
            if not info.name.startswith(SKIP_PREFIXES):
                names.append(info.name)
    return names


@pytest.mark.parametrize("name", _modules())
def test_module_imports(name):
    importlib.import_module(name)


def _tiny_dit_config():
    from abc_minimal.config import DiTConfig

    return dataclasses.replace(
        DiTConfig(),
        hidden_size=64,
        depth=2,
        num_heads=4,
        chunk_length=8,
        vit_embed_dim=64,
        vit_depth=1,
        vit_num_heads=4,
        vision_pool_num_queries=2,
        vision_pool_num_heads=2,
    )


def _batch(config, batch_size=2):
    images = {cam: torch.randn(batch_size, 3, 224, 224) for cam in config.camera_keys}
    return {
        "state": torch.randn(batch_size, config.state_dim),
        "actions": torch.randn(batch_size, config.chunk_length, config.action_dim),
        "images": images,
        "task_vec_clip": torch.randn(batch_size, config.task_embed_dim),
    }


def test_dit_train_step_sample_and_checkpoint_roundtrip(tmp_path):
    from abc_minimal.dit import DiTPolicy

    torch.manual_seed(0)
    config = _tiny_dit_config()
    model = DiTPolicy(config)
    batch = _batch(config)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3
    )
    loss = model(batch, max_action_prefix=4)
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()

    model.eval()
    noise = torch.randn(2, config.chunk_length, config.action_dim)
    actions = model.sample_actions(batch, num_steps=2, noise=noise)
    assert actions.shape == (2, config.chunk_length, config.action_dim)
    assert torch.isfinite(actions).all()

    path = tmp_path / "tiny.pt"
    torch.save({"model": model.state_dict()}, path)
    restored = DiTPolicy(config)
    restored.load_state_dict(torch.load(path, map_location="cpu")["model"])
    restored.eval()
    torch.testing.assert_close(
        restored.sample_actions(batch, num_steps=2, noise=noise), actions
    )


def _sim_assets_present():
    return (REPO_ROOT / "abc_sim" / "models" / "assets" / "i2rt_yam").is_dir()


@pytest.mark.skipif(
    not _sim_assets_present() and not os.environ.get("ABC_REQUIRE_SIM"),
    reason="sim assets missing: run `uv run prepare.py --sim-task put_plastic_bottles_in_bin`",
)
def test_sim_example_rollout():
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "abc_sim" / "example_api_rollout.py")],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "chunk_step" in result.stdout
