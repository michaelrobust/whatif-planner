"""What-if pipeline: question -> typed scenario patches (LLM) -> LP solve -> diff -> grounded explanation (LLM).

Unlike code-generating approaches, the LLM never writes executable code: it fills a whitelisted, typed
patch schema that is validated before it touches the model.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from .network import WEEKS, Network, diff, solve

ROOT = Path(__file__).resolve().parent.parent
CASSETTES = ROOT / "cassettes"
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}  # USD / 1M tokens, 2026-11-03


class Op(str, Enum):
    scale_demand = "scale_demand"
    scale_capacity = "scale_capacity"
    close_lane = "close_lane"
    scale_transport_cost = "scale_transport_cost"
    scale_production_cost = "scale_production_cost"


class Patch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Op
    sku: str | None  # None = all SKUs
    dc: str | None  # None = all DCs
    factory: str | None  # None = all factories
    week_start: int | None  # None = whole horizon
    week_end: int | None
    factor: float | None  # multiplier; 0 = outage; None for close_lane


class ParseResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    in_scope: bool
    patches: list[Patch]
    assumptions: str


class PatchError(ValueError):
    pass


def _weeks(p: Patch) -> list[int]:
    a = p.week_start or WEEKS[0]
    b = p.week_end or WEEKS[-1]
    if not (WEEKS[0] <= a <= b <= WEEKS[-1]):
        raise PatchError(f"weeks {a}-{b} outside 1-8")
    return list(range(a, b + 1))


def apply_patches(net: Network, patches: list[Patch]) -> Network:
    m = net.clone()
    for p in patches:
        for ref, pool in ((p.sku, m.skus), (p.dc, m.dcs), (p.factory, m.factories)):
            if ref is not None and ref not in pool:
                raise PatchError(f"unknown id {ref}")
        ws = _weeks(p)
        if p.op != Op.close_lane and (p.factor is None or p.factor < 0 or p.factor > 10):
            raise PatchError("factor must be in [0, 10]")
        if p.op == Op.scale_demand:
            for (d, k, w) in m.demand:
                if (p.dc in (None, d)) and (p.sku in (None, k)) and w in ws:
                    m.demand[(d, k, w)] *= p.factor
        elif p.op == Op.scale_capacity:
            if p.factory is None:
                raise PatchError("scale_capacity needs a factory")
            for w in ws:
                m.capacity[(p.factory, w)] *= p.factor
        elif p.op == Op.close_lane:
            for f in m.factories:
                for d in m.dcs:
                    if p.factory in (None, f) and p.dc in (None, d):
                        for w in ws:
                            m.closed_lanes.add((f, d, w))
        elif p.op == Op.scale_transport_cost:
            for (f, d) in m.transport:
                if p.factory in (None, f) and p.dc in (None, d):
                    m.transport[(f, d)] *= p.factor
        elif p.op == Op.scale_production_cost:
            for f, fd in m.factories.items():
                if p.factory in (None, f):
                    for k in fd["prod_cost"]:
                        if p.sku in (None, k):
                            fd["prod_cost"][k] *= p.factor
    return m


def master_data(net: Network) -> str:
    lines = ["SKUs: " + "; ".join(f"{k} = {v}" for k, v in net.skus.items()),
             "Co-manufacturers (factories): " + "; ".join(f"{f} = {d['name']} ({d['region']}), makes {', '.join(d['skus'])}, capacity {d['cap']} units/week" for f, d in net.factories.items()),
             "Distribution centers: " + "; ".join(f"{d} = {v['name']} ({v['region']})" for d, v in net.dcs.items()),
             f"Planning horizon: weeks {WEEKS[0]}-{WEEKS[-1]} (week 1 = this week)."]
    return "\n".join(lines)


# ------------------------------------------------------------------------ LLM gateway
@dataclass
class Gateway:
    mode: str = "replay"  # replay | record | cache
    calls: list[dict] = field(default_factory=list)

    def __post_init__(self):
        CASSETTES.mkdir(exist_ok=True)
        self._client = None
        if self.mode != "replay":
            import anthropic
            key = (os.environ.get("ANTHROPIC_API_KEY") or "").strip() or None
            self._client = anthropic.Anthropic(api_key=key, max_retries=3, timeout=120.0)

    def create(self, **req) -> tuple[str, dict]:
        key = hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()[:24]
        path = CASSETTES / f"{key}.json"
        if self.mode == "replay" or (self.mode == "cache" and path.exists()):
            if not path.exists():
                raise RuntimeError("missing cassette; run with mode=record/cache")
            rec = json.loads(path.read_text())
        else:
            t0 = time.perf_counter()
            msg = self._client.messages.create(**req)
            text = "".join(b.text for b in msg.content if b.type == "text")
            pin, pout = PRICES[req["model"]]
            rec = {"text": text, "latency_ms": (time.perf_counter() - t0) * 1000, "input_tokens": msg.usage.input_tokens,
                   "output_tokens": msg.usage.output_tokens,
                   "cost_usd": (msg.usage.input_tokens * pin + msg.usage.output_tokens * pout) / 1e6}
            path.write_text(json.dumps(rec))
        self.calls.append(rec)
        return rec["text"], rec


def _schema(model: type[BaseModel]) -> dict:
    s = model.model_json_schema()

    def strip(o):
        if isinstance(o, dict):
            o.pop("title", None)
            o.pop("default", None)
            for v in o.values():
                strip(v)
        elif isinstance(o, list):
            for v in o:
                strip(v)
    strip(s)
    return s


def load_prompt(name: str) -> str:
    return (ROOT / "planner" / "prompts" / f"{name}.md").read_text()


@dataclass
class Answer:
    question: str
    parse: ParseResult | None
    error: str | None
    diff: dict | None
    explanation: str | None
    latency_ms: float
    cost_usd: float


def answer(question: str, net: Network, gw: Gateway, model: str = "claude-haiku-5-5", parser_version: str = "parser_v1", explain_version: str = "explain_v2",
           explain: bool = True) -> Answer:
    n0 = len(gw.calls)
    sys_p = load_prompt(parser_version).format(master_data=master_data(net))
    text, _ = gw.create(model=model, max_tokens=3000, system=sys_p, messages=[{"role": "user", "content": question}],
                        output_config={"effort": "low", "format": {"type": "json_schema", "schema": _schema(ParseResult)}})
    try:
        parsed = ParseResult.model_validate_json(text)
    except Exception as e:  # noqa: BLE001
        return _done(question, None, f"parse: {e}", None, None, gw, n0)
    if not parsed.in_scope:
        return _done(question, parsed, None, None, None, gw, n0)
    try:
        scen = apply_patches(net, parsed.patches)
    except PatchError as e:
        return _done(question, parsed, f"patch: {e}", None, None, gw, n0)
    d = diff(solve(net), solve(scen))
    expl = None
    if explain:
        expl, _ = gw.create(model=model, max_tokens=1500, system=load_prompt(explain_version),
                            messages=[{"role": "user", "content": f"Question: {question}\n\nScenario applied: {parsed.model_dump_json()}\n\nSolver comparison (JSON):\n{json.dumps(d)}"}],
                            output_config={"effort": "low"})
    return _done(question, parsed, None, d, expl, gw, n0)


def _done(q, parsed, err, d, expl, gw, n0) -> Answer:
    calls = gw.calls[n0:]
    return Answer(q, parsed, err, d, expl, sum(c["latency_ms"] for c in calls), sum(c["cost_usd"] for c in calls))


# ------------------------------------------------------------------- faithfulness check
NUM = re.compile(r"(?<![A-Za-z-])\$?-?\d[\d,]*(?:\.\d+)?%?")


def numbers_in(text: str) -> list[float]:
    out = []
    for m in NUM.findall(text or ""):
        t = m.replace("$", "").replace(",", "").replace("%", "")
        try:
            out.append(abs(float(t)))
        except ValueError:
            pass
    return out


def grounded_numbers(d: dict, question: str) -> set[float]:
    vals: set[float] = set()

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, (int, float)):
            vals.add(abs(float(o)))
            vals.add(abs(float(o)) * 100)  # fractions quoted as percentages
    walk(d)
    vals |= {abs(x) for x in numbers_in(question)}
    vals |= set(float(w) for w in WEEKS)
    return vals


def unsupported_numbers(explanation: str, d: dict, question: str) -> list[float]:
    """Numbers in the explanation that match nothing the solver returned (within 1% or rounding)."""
    allowed = grounded_numbers(d, question)
    bad = []
    for x in numbers_in(explanation):
        if x < 10 and float(x).is_integer():
            continue  # small integers: ordinals, counts of lanes, etc.
        ok = any(abs(x - a) <= max(0.01 * a, 0.6) or (a >= 1000 and abs(x * 1000 - a) <= 0.01 * a) for a in allowed)
        ok = ok or any(abs(x - a) <= 0.051 * max(a, 1) for a in allowed if a >= 1000 and round(a, -3) == round(x, -3))
        if not ok:
            bad.append(x)
    return bad
