"""Masked scalar loss aggregation for the Dr. GRPO bonus."""

import math


def aggregate_dr_grpo(per_token, mask, max_completion_length, loss_type="dr_grpo"):
    if (not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask)
            or type(max_completion_length) is not int or max_completion_length < 1
            or loss_type not in ("dr_grpo", "grpo", "dapo")):
        raise ValueError("Invalid loss batch or aggregation type.")
    total, kept_count, sequence_means = 0.0, 0, []
    for losses, row_mask in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(row_mask, list) or len(losses) != len(row_mask):
            raise ValueError("Loss and mask rows must have equal length.")
        selected = []
        for loss, enabled in zip(losses, row_mask):
            if (isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss)
                    or type(enabled) is not int or enabled not in (0, 1)):
                raise ValueError("Loss and mask values are invalid.")
            if enabled:
                selected.append(loss)
        total += sum(selected)
        kept_count += len(selected)
        sequence_means.append(sum(selected) / len(selected) if selected else 0.0)
    if loss_type == "dr_grpo":
        return total / (len(per_token) * max_completion_length) if per_token else 0.0
    if loss_type == "grpo":
        return sum(sequence_means) / len(sequence_means) if sequence_means else 0.0
    return total / kept_count if kept_count else 0.0
