"""CPU tests for the RTC action prefix used by sim eval.

No checkpoint or simulator: the prefix bookkeeping is plain numpy, and the
sampler check uses a tiny randomly initialised DiT.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch


class _RecordingPolicy:
    """Stands in for the network only: records what RTCManager hands infer()."""

    def __init__(self, chunk_length, action_dim):
        self.chunk_length = chunk_length
        self.action_dim = action_dim
        self.action_prefix = None
        self.prefix_length = None

    def infer(self, obs, noise=None, action_prefix=None, prefix_length=0):
        self.action_prefix = np.array(action_prefix)
        self.prefix_length = prefix_length
        return np.zeros((self.chunk_length, self.action_dim), dtype=np.float32)


# max_action_prefix is an exclusive bound, so the longest trained prefix is one less.
@pytest.mark.parametrize(
    ("trained_max_prefix", "expected_prefix"), [(8, 4), (3, 2), (1, 0), (0, 0)]
)
def test_rtc_prefix_capped_to_the_checkpoint_range(trained_max_prefix, expected_prefix):
    from abc_minimal.config import DiTConfig, SimEvalConfig
    from abc_minimal.eval_policy import RTCManager, resolve_prefix_length

    model_config = DiTConfig()
    config = SimEvalConfig(checkpoint="unused.pt")  # default: --rtc, prefix 4, lead 4
    assert resolve_prefix_length(config, trained_max_prefix, model_config) == 0
    assert config.rtc_prefix_length == expected_prefix

    policy = _RecordingPolicy(model_config.chunk_length, model_config.action_dim)
    rtc = RTCManager(
        policy,
        prefix_length=config.rtc_prefix_length,
        inference_lead_steps=config.rtc_inference_lead_steps,
        execute_chunk_dim=config.execute_chunk_dim,
    )
    current = np.random.default_rng(0).standard_normal(
        (model_config.chunk_length, model_config.action_dim), dtype=np.float32
    )
    try:
        rtc.start(
            {"state": np.zeros(model_config.state_dim, np.float32)}, current, None
        )
        next_actions, _, _ = rtc.get()
    finally:
        rtc.close()

    # The prefix is the tail of the executing chunk: the actions still to run
    # when the next inference starts. Everything after it is left for the model.
    executed = current[: config.execute_chunk_dim]
    np.testing.assert_array_equal(
        policy.action_prefix[:expected_prefix],
        executed[config.execute_chunk_dim - expected_prefix :],
    )
    assert not policy.action_prefix[expected_prefix:].any()
    assert policy.prefix_length == expected_prefix
    assert next_actions.shape == (
        model_config.chunk_length - expected_prefix,
        model_config.action_dim,
    )


def test_zero_length_rtc_prefix_samples_like_the_unprefixed_sampler():
    from abc_minimal.config import DiTConfig
    from abc_minimal.dit import DiTPolicy

    torch.manual_seed(0)
    config = dataclasses.replace(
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
    model = DiTPolicy(config).eval()
    batch = {
        "state": torch.randn(2, config.state_dim),
        "images": {cam: torch.randn(2, 3, 224, 224) for cam in config.camera_keys},
        "task_vec_clip": torch.randn(2, config.task_embed_dim),
    }
    noise = torch.randn(2, config.chunk_length, config.action_dim)
    prefix = torch.zeros(2, config.chunk_length, config.action_dim)

    torch.testing.assert_close(
        model.sample_actions_rtc(
            batch, prefix, prefix_length=0, num_steps=2, noise=noise
        ),
        model.sample_actions(batch, num_steps=2, noise=noise),
    )
