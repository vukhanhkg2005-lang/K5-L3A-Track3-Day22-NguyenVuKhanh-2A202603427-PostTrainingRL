"""Tests with hand-calculated examples for Bonus S4 (Dr. GRPO vs GRPO/DAPO)."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo_variant import dr_grpo_advantages, dr_grpo_aggregate_loss


def test_dr_grpo_removes_std_scaling_hand_calc():
    # Group [1, 0, 0, 1] has mean=0.5 -> unscaled advantages are [+0.5, -0.5, -0.5, +0.5]
    # whereas GRPO divides by sample std (~0.577 + 1e-4) giving ~ +/-0.8659.
    rewards = [1.0, 0.0, 0.0, 1.0]
    assert dr_grpo_advantages(rewards, 4) == pytest.approx([0.5, -0.5, -0.5, 0.5])
    grpo_adv, _ = group_advantages(rewards, 4, scale="group")
    assert abs(grpo_adv[0]) > abs(dr_grpo_advantages(rewards, 4)[0])


def test_dr_grpo_loss_removes_length_bias_hand_calc():
    # Batch of 2 completions with max_len=4: [[-1], [1, 1, 1]], all mask=1.
    # GRPO: ((-1/1) + (3/3)) / 2 = 0.0
    # DAPO: (-1 + 1 + 1 + 1) / 4 = 0.5
    # Dr. GRPO (max_len=4): (-1 + 1 + 1 + 1) / (2 * 4) = 2 / 8 = 0.25
    tokens = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(tokens, mask, max_len=4) == pytest.approx(0.25)
