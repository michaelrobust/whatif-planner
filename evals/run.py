"""Run the what-if pipeline over a question set and grade it.

  python -m evals.run --set dev --model claude-haiku-5-5 --parser parser_v1 --mode cache
  python -m evals.run --set dev --model claude-haiku-5-5 --llm-only --mode cache     # ablation: no solver
"""

import argparse
import json
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from planner.network import build_network, solve
from planner.whatif import Gateway, Patch, answer, apply_patches, master_data, unsupported_numbers

from .questions import grade

ROOT = Path(__file__).parent


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def llm_only(q, net, gw, model):
    """Ablation: the model sees the same data and the baseline plan and estimates the impact itself."""
    base = solve(net)
    data = {"capacity_per_week": {f: d["cap"] for f, d in net.factories.items()},
            "prod_cost": {f: d["prod_cost"] for f, d in net.factories.items()},
            "freight": {f"{f}->{d}": c for (f, d), c in net.transport.items()},
            "weekly_demand": {f"{d}|{k}": [net.demand[(d, k, w)] for w in range(1, 9)] for d in net.dcs for k in net.skus},
            "initial_inventory": {f"{d}|{k}": v for (d, k), v in net.init_inv.items()},
            "unmet_penalty_per_unit": net.unmet_penalty, "holding_cost_per_unit_week": net.holding_cost,
            "baseline": base.kpis()}
    schema = {"type": "object", "properties": {"total_cost_delta": {"type": "number"}, "unmet_units_delta": {"type": "number"}},
              "required": ["total_cost_delta", "unmet_units_delta"], "additionalProperties": False}
    text, rec = gw.create(model=model, max_tokens=16000, system="You are a supply-chain planning analyst. Estimate the impact of the scenario on the 8-week plan. "
                          "The plan is re-optimised (cost-minimising) after the change.\n\n" + master_data(net),
                          messages=[{"role": "user", "content": f"Data:\n{json.dumps(data)}\n\nScenario: {q}\n\nReturn your best estimate of the change in total cost ($) and in unmet demand (units)."}],
                          output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}})
    try:
        return json.loads(text), rec
    except json.JSONDecodeError:  # no answer (e.g. ran out of tokens while reasoning) counts as wrong
        return {"total_cost_delta": float("nan"), "unmet_units_delta": float("nan")}, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--parser", default="parser_v1")
    ap.add_argument("--explain", default="explain_v2")
    ap.add_argument("--mode", default="replay")
    ap.add_argument("--llm-only", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    qs = [json.loads(l) for l in (ROOT / "data" / f"{a.set}.jsonl").read_text().splitlines() if l]
    net = build_network()
    base = solve(net)
    name = f"{a.set}-{'llmonly' if a.llm_only else a.parser + '-' + a.explain}-{a.model}"

    if a.llm_only:
        def one(q):
            gw = Gateway(a.mode)
            est, rec = llm_only(q["question"], net, gw, a.model)
            truth = solve(apply_patches(net, [Patch.model_validate(p) for p in q["patches"]]))
            tc, tu = truth.total_cost - base.total_cost, truth.unmet_units - base.unmet_units
            ok = abs(est["total_cost_delta"] - tc) <= max(0.10 * abs(tc), 500) and abs(est["unmet_units_delta"] - tu) <= max(0.10 * abs(tu), 50)
            return {"qid": q["qid"], "family": q["family"], "correct": ok, "est": est, "truth": [round(tc, 2), round(tu, 1)],
                    "latency_ms": rec["latency_ms"], "cost_usd": rec["cost_usd"]}
        qs = [q for q in qs if q["in_scope"]]
    else:
        def one(q):
            gw = Gateway(a.mode)
            ans = answer(q["question"], net, gw, a.model, a.parser, a.explain)
            g = grade(net, q, ans.parse)
            bad = unsupported_numbers(ans.explanation or "", ans.diff or {}, q["question"]) if ans.explanation else []
            return {"qid": q["qid"], "family": q["family"], "correct": g["correct"], "reason": g["reason"] or ans.error or "",
                    "explanation": ans.explanation, "unsupported_numbers": bad, "latency_ms": ans.latency_ms, "cost_usd": ans.cost_usd}

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(one, qs))
    lat = [r["latency_ms"] / 1000 for r in rows]
    summary = {"run": name, "n": len(rows), "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 3),
               "latency_p50_s": round(pct(lat, .5), 2), "latency_p95_s": round(pct(lat, .95), 2),
               "cost_per_question_usd": round(statistics.mean(r["cost_usd"] for r in rows), 5),
               "by_family": {f: f"{sum(r['correct'] for r in rows if r['family'] == f)}/{sum(1 for r in rows if r['family'] == f)}" for f in sorted({r['family'] for r in rows})}}
    if not a.llm_only:
        expl = [r for r in rows if r["explanation"]]
        summary["explanations"] = len(expl)
        summary["explanations_with_unsupported_numbers"] = sum(1 for r in expl if r["unsupported_numbers"])
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))
    for r in rows:
        if not r["correct"]:
            print("FAIL", r["qid"], r["family"], str(r.get("reason") or (r.get("est"), r.get("truth")))[:300])


if __name__ == "__main__":
    main()
