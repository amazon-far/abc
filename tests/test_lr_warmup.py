"""The training LR schedule: linear warmup, then constant."""

import pytest
import torch

from abc_minimal.train_loop import warmup_lr_scale


def test_linear_warmup_then_constant():
    scales = [warmup_lr_scale(step, 4) for step in range(6)]
    assert scales == [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]


@pytest.mark.parametrize("warmup_steps", [0, 1])
def test_no_warmup_trains_at_the_base_lr_from_the_first_step(warmup_steps):
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: warmup_lr_scale(step, warmup_steps)
    )
    rates = []
    for _ in range(3):
        rates.append(scheduler.get_last_lr()[0])
        optimizer.step()
        scheduler.step()
    assert rates == [1e-4] * 3
