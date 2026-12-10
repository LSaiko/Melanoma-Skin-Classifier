import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import confirm as F  # noqa: E402


def test_decision_rule_requires_point_and_positive_ci_lower():
    assert F.decide(0.012, 0.001) is True
    assert F.decide(0.02, -0.01) is False      # CI includes zero
    assert F.decide(0.009, 0.5) is False       # point below +0.01
    assert F.decide(0.01, 0.0) is False        # CI lower bound must be strictly > 0


def test_fold_seed_is_seven_and_outputs_are_separate():
    assert F.FOLD_SEED == 7
    assert F.DIR.endswith(os.path.join("docs", "confirm"))
    assert F.CK.endswith(os.path.join("checkpoints", "confirm"))
