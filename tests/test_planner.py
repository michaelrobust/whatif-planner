import json
import subprocess
import sys
from pathlib import Path

import pytest

from evals.questions import equivalent, grade
from planner.network import build_network, diff, solve
from planner.whatif import ParseResult, Patch, PatchError, apply_patches, unsupported_numbers

NET = build_network()
DATA = Path(__file__).parent.parent / "evals" / "data"


def P(**kw):
    base = dict(op="scale_demand", sku=None, dc=None, factory=None, week_start=None, week_end=None, factor=None)
    base.update(kw)
    return Patch(**base)


def test_baseline_is_optimal_and_fully_served():
    s = solve(NET)
    assert s.status == "OPTIMAL" and s.unmet_units < 1e-6


def test_reference_patches_grade_correct():
    for f in ("dev", "holdout"):
        for line in (DATA / f"{f}.jsonl").read_text().splitlines():
            q = json.loads(line)
            pr = ParseResult(in_scope=q["in_scope"], patches=[Patch.model_validate(p) for p in q["patches"]], assumptions="")
            assert grade(NET, q, pr)["correct"], q["qid"]


def test_stress_run_catches_wrong_but_harmless_patch():
    # Delta is idle in the baseline, so a wrong capacity cut on it changes nothing there - but it must still fail.
    ref = [P(op="scale_capacity", factory="FAC-BRAVO", week_start=2, week_end=4, factor=0.5).model_dump(mode="json")]
    wrong = [P(op="scale_capacity", factory="FAC-DELTA", week_start=2, week_end=4, factor=0.5).model_dump(mode="json")]
    assert not equivalent(NET, wrong, ref)


@pytest.mark.parametrize("patch", [
    P(op="scale_capacity", factory="FAC-NOPE", factor=0.5),
    P(op="scale_capacity", factory="FAC-ALPHA", week_start=7, week_end=9, factor=0.5),
    P(op="scale_demand", factor=-1),
    P(op="scale_capacity", factor=0.5),
])
def test_invalid_patches_are_rejected(patch):
    with pytest.raises(PatchError):
        apply_patches(NET, [patch])


def test_outage_creates_unmet_demand():
    s = solve(apply_patches(NET, [P(op="scale_capacity", factory="FAC-BRAVO", factor=0.0)]))
    assert s.unmet_units > 1000


def test_diff_is_deterministic_across_hash_seeds():
    code = ("import json;from planner.network import build_network,solve,diff;from planner.whatif import apply_patches,Patch;"
            "n=build_network();b=solve(n);s=solve(apply_patches(n,[Patch(op='close_lane',sku=None,dc='DC-NJ',factory='FAC-ALPHA',"
            "week_start=None,week_end=None,factor=None)]));print(json.dumps(diff(b,s)))")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={"PYTHONHASHSEED": s, "PATH": "/usr/bin"},
                           cwd=Path(__file__).parent.parent).stdout for s in ("1", "2", "3")}
    assert len(outs) == 1


def test_faithfulness_check_flags_invented_numbers():
    b = solve(NET)
    s = solve(apply_patches(NET, [P(op="scale_capacity", factory="FAC-BRAVO", week_start=1, week_end=4, factor=0.0)]))
    d = diff(b, s)
    good = f"Total cost rises by ${d['delta']['total_cost']:,.2f} and unmet demand rises by {d['delta']['unmet_units']:,.1f} units."
    bad = good + " Roughly $48,123 of that is lost margin."
    assert unsupported_numbers(good, d, "q") == []
    assert 48123.0 in unsupported_numbers(bad, d, "q")
