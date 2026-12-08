import pytest

from submission.stretch.dr_grpo import aggregate_dr_grpo
from submission.stretch.json_verifier import verify_json


@pytest.mark.parametrize("text,answer,expected", [
    ('{"net_quantity":-3}', "-3", True),
    ('{"net_quantity":0}', "0", True),
    ('{"net_quantity":2}', "3", False),
    ('{"net_quantity":2,"net_quantity":2}', "2", False),
    ('{"net_quantity":true}', "1", False),
    ('{"net_quantity":"2"}', "2", False),
    ('{"net_quantity":2.0}', "2", False),
    ('{"net_quantity":2', "2", False),
])
def test_json_verifier_cases(text, answer, expected):
    assert verify_json(text, answer) is expected


def test_dr_grpo_mask_and_hand_calculation():
    losses = [[2, 999, 999, 999], [3, 5, 999, 999]]
    mask = [[1, 0, 0, 0], [1, 1, 0, 0]]
    assert aggregate_dr_grpo(losses, mask, 4) == pytest.approx(1.25)
    assert aggregate_dr_grpo(losses, mask, 4, "grpo") == pytest.approx(3.0)
    assert aggregate_dr_grpo(losses, mask, 4, "dapo") == pytest.approx(10 / 3)
