"""Bonus S4: Dr. GRPO objective variant (unbiased group advantage and fixed-scale loss)."""

import math


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Compute Dr. GRPO advantages: r_i - mean(group), without dividing by group std."""
    if not isinstance(rewards, list) or type(G) is not int or G < 1 or len(rewards) % G != 0:
        raise ValueError("Invalid rewards or G.")
    if any(type(r) not in (int, float) or not math.isfinite(r) for r in rewards):
        raise ValueError("Rewards must be finite numbers.")
    advantages = []
    for start in range(0, len(rewards), G):
        group = rewards[start : start + G]
        mean_g = sum(group) / G
        advantages.extend(float(r) - mean_g for r in group)
    return advantages


def dr_grpo_aggregate_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Aggregate token losses normalized by G * max_len (removing 1/L_i length bias)."""
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length.")
    if type(max_len) is not int or max_len <= 0:
        raise ValueError("max_len must be a positive int.")
    if not per_token:
        return 0.0
    total = 0.0
    for row_losses, row_mask in zip(per_token, mask):
        if len(row_losses) != len(row_mask):
            raise ValueError("Row length mismatch.")
        for loss_val, m in zip(row_losses, row_mask):
            if type(m) is not int or m not in (0, 1):
                raise ValueError("Mask values must be 0 or 1.")
            if m == 1:
                total += float(loss_val)
    return total / (len(per_token) * max_len)
