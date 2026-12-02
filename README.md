# What-if Planner - natural-language scenarios on a production & distribution LP

Planners ask questions like *"Bravo Beverages loses 50% capacity in weeks 2-4 and drink demand at
Ontario jumps 30% - impact?"*. The system answers with exact numbers from a re-optimised 8-week plan
and a short explanation.

```
question --(Claude, structured output)--> typed scenario patches --(validate)--> apply to network
        --> solve baseline + scenario (OR-Tools LP) --> deterministic diff --(Claude)--> grounded explanation
```

The idea follows [OptiGuide](https://github.com/microsoft/OptiGuide) (Microsoft Research,
arXiv:2307.03875): the LLM frames the question, an optimiser computes the answer. The difference:
OptiGuide has the LLM **write code** that is executed against the model; here the LLM only fills a
**whitelisted, typed patch schema** (`scale_demand`, `scale_capacity`, `close_lane`,
`scale_transport_cost`, `scale_production_cost`), which is validated before it touches the model -
no generated code is ever executed.

## Results

| configuration | dev (30) | holdout (30) | median error on cost impact | $/question | p95 |
|---|---|---|---|---|---|
| **LLM parses -> solver computes (Haiku 5.5)** | **100%** | **100%** | 0 (exact) | **$0.00057** | 6.8 s |
| LLM parses -> solver computes (Sonnet 5.5) | - | 100% | 0 (exact) | $0.0093 | 5.1 s |
| LLM estimates the impact itself (Haiku 5.5), same data | 27% | 42% | 28% | $0.0017 | 19.7 s |
| LLM estimates the impact itself (Sonnet 5.5), same data | - | 27% | 32% | $0.031 | 77.5 s |

- Accuracy for the pipeline = **execution equivalence**: the predicted patches must give the same total
  cost and unmet demand as the reference patches on the normal network **and** on a stressed network
  (demand x1.25), so a wrong patch that happens to change nothing cannot pass. Out-of-scope questions
  (including a prompt-injection attempt) must be declined: 8/8 declined.
- For the LLM-only ablation a question counts as correct if both the cost change and the unmet-demand
  change are within 10%. Even the larger model was right on about a quarter of questions and took up to
  77 s - the optimiser is what makes the answers trustworthy. (LLM-only runs vary between runs; an
  earlier Sonnet run with a lower token limit scored 46%.)
- Explanations: every number must appear in the solver output. The first review found 4/26
  explanations with numbers the solver had not returned - all were correct differences the model had
  computed itself. Adding the cost-component deltas to the solver diff removed the need for any model
  arithmetic: **0/26 dev and 0/26 holdout explanations with unsupported numbers.**
- The same review caught a reproducibility bug: tie ordering in the diff depended on Python's hash
  seed, so recorded responses could not be replayed. Fixed and covered by a test.

## Model

`planner/network.py` - 4 SKUs, 4 co-manufacturers (shared weekly capacity, SKU-specific conversion cost),
3 DCs, 8 weeks with seasonality, initial inventory, freight per lane, holding cost and a per-SKU penalty
for unmet demand. LP with GLOP; a solve takes a few milliseconds, so every question re-solves both plans.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests
.venv/bin/python -m evals.run --set holdout --mode replay                 # free, recorded responses
.venv/bin/python -m evals.run --set holdout --llm-only --mode replay      # ablation
.venv/bin/python -m evals.run --set dev --mode cache                      # live for new questions (ANTHROPIC_API_KEY)
```

## Limits / next steps

- Synthetic network and template-generated questions (9 families incl. compound and out-of-scope).
- Patches cover the common planning levers; new levers (new DC, new SKU, MOQ) need new typed operations.
- Next: multi-turn follow-ups ("and if we also expedite?"), and exposing the planner as a tool to the
  exception-handling agent.

## Related projects

One principle across all four: the LLM turns unstructured input (emails, questions, sales notes) into
typed, validated structure; solvers and ML models compute the numbers; deterministic evals decide what ships.

- [supply-exception-agent](https://github.com/michaelrobust/supply-exception-agent) - tool-using agent: supplier emails -> approval-ready PO/TO plans (OR-Tools MILP)
- [agent-eval-harness](https://github.com/michaelrobust/agent-eval-harness) - versioned prompts, golden sets, failure registry and CI promotion gate
- [demand-forecast-sop](https://github.com/michaelrobust/demand-forecast-sop) - quantile demand forecasting with LLM-structured sales intelligence
- [whatif-planner](https://github.com/michaelrobust/whatif-planner) - natural-language what-if scenarios on a production & distribution LP

License: MIT
