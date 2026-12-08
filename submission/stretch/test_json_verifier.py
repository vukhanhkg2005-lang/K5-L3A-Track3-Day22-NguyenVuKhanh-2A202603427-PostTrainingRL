"""Tests for Bonus S3 JSON verifier."""

import pytest

from submission.stretch.json_verifier import verify_json_net_quantity


@pytest.mark.parametrize(
    "text,answer,truncated,expected",
    [
        ('{"net_quantity": 12}', "12", False, 1.0),
        ('  {"net_quantity": -24}\n', "-24", False, 1.0),
        ('{"net_quantity": 0}', "0", False, 1.0),
        # Duplicate keys must be rejected even if the last value matches.
        ('{"net_quantity": 5, "net_quantity": 12}', "12", False, 0.0),
        # Boolean must not pass as int (True == 1, False == 0 in Python).
        ('{"net_quantity": true}', "1", False, 0.0),
        ('{"net_quantity": false}', "0", False, 0.0),
        # Wrong value, wrong type, extra keys, malformed JSON, truncated.
        ('{"net_quantity": 13}', "12", False, 0.0),
        ('{"net_quantity": "12"}', "12", False, 0.0),
        ('{"net_quantity": 12.0}', "12", False, 0.0),
        ('{"net_quantity": 12, "note": "ok"}', "12", False, 0.0),
        ('Kết quả: {"net_quantity": 12}', "12", False, 0.0),
        ('{"net_quantity": 12}', "12", True, 0.0),
    ],
)
def test_verify_json_net_quantity(text, answer, truncated, expected):
    assert verify_json_net_quantity(text, answer, truncated) == expected
