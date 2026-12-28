"""CPU test for the prompts the trainer's startup log reports per component."""

from __future__ import annotations

import json

import numpy as np


def _write_episode(root, name, metadata, steps=120):
    from abc_minimal.config import DiTConfig

    config = DiTConfig()
    episode = root / name
    episode.mkdir()
    np.zeros((steps, config.state_dim + config.action_dim)).tofile(
        episode / "states_actions.bin"
    )
    (episode / "episode_metadata.json").write_text(json.dumps(metadata))


def test_startup_log_reports_prompts_not_timelines(tmp_path):
    from abc_minimal import train_loop
    from abc_minimal.config import DiTConfig
    from abc_minimal.dataloader import episode_prompts, scan_episodes

    drawer = "sim_multi_drawer_search"
    _write_episode(
        tmp_path,
        "episode_a",
        {
            "task_name": drawer,
            "prompt_timeline": [
                {"frame": 0, "prompt": "find the measuring cup"},
                {"frame": 40, "prompt": "find the dish brush"},
                {"frame": 90, "prompt": "finished"},
            ],
        },
    )
    _write_episode(
        tmp_path,
        "episode_b",
        {
            "task_name": drawer,
            "prompt_timeline": [
                {"frame": 0, "prompt": "find the measuring cup"},
                {"frame": 55, "prompt": "find the dish brush"},
                {"frame": 101, "prompt": "finished"},
            ],
        },
    )
    _write_episode(tmp_path, "episode_c", {"task_name": "throw_plastic_bottles_in_bin"})

    episodes = scan_episodes(tmp_path, "", DiTConfig())
    assert episode_prompts(episodes) == [
        "find the dish brush",
        "find the measuring cup",
        "finished",
        "throw plastic bottles in bin",
    ]
    # The trainer logs through the same helper.
    assert train_loop.episode_prompts is episode_prompts
