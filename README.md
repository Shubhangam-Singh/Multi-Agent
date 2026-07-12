# InsightCrew 🔍

**A 6-agent autonomous data-analysis system: upload a CSV, ask a question in plain English, and an AI team plans, cleans, analyzes, verifies, visualizes, and reports — with evidence and honest limitations.**

Built with LangGraph + a provider-agnostic LLM layer (Gemini / DeepSeek / Groq / Cerebras / Mistral / OpenRouter via the OpenAI SDK), pandas, matplotlib, and Streamlit. No GPU required — the models run in the cloud; your machine only runs Python.

---

## Measured results (10-question ground-truth benchmark)

| Metric | Value |
|---|---|
| End-to-end accuracy (full pipeline) | **90%** (9/10) |
| Accuracy without the Critic (ablation) | 80% (8/10) |
| **Critic's contribution** | **+10 accuracy points** |
| Avg. time per question (with critic) | 77 s |
| Avg. time per question (no critic) | 53 s |
| LLM-judge / human agreement | __% (manual calibration pending) |

**The ablation in one anecdote:** on the "which sub-category leads sales?" question, the no-critic build shipped a report admitting *"an error prevented analysis."* The full build's Critic caught the failed step, sent it back with specific feedback, and the retried analysis answered correctly (Phones, ~$327.8K).

**The honest failure:** the one question both builds missed asks for the best sales month — a deliberately adversarial question that requires correct day-first date parsing. Both runs mis-parsed `DD/MM/YYYY` dates on that question, and the Critic can't catch it: it reviews printed evidence and the wrong numbers were internally consistent. Verification-by-review has limits; recomputation would be the next defense.

---

## Architecture

```
                 ┌─────────────────────────────────────────────┐
                 │              shared PipelineState            │
                 │  (the "whiteboard" every agent reads/writes) │
                 └─────────────────────────────────────────────┘

 START → 🧭 Planner → 🧹 Cleaner → 🔬 Analyst → 🧐 Critic ──approved──→ 📊 Visualizer → 📝 Reporter → END
                                       ↑              │
                                       └──rejected────┘
                                    (max 2 retries, enforced by
                                     graph routing — not by agents)
```

- **Agents never talk to each other** — each reads from and writes to a shared state dict. Any node can be debugged by printing the state it received.
- **Only the Critic can send work backwards**, with a specific, actionable rejection reason. The retry cap lives in the *graph's* routing function, so no agent controls its own re-entry.
- **Two nested self-repair loops:** the Analyst and Visualizer retry crashed scripts up to 3 times (feeding the traceback back to the model); the Critic loop retries the whole analysis up to 2 times (feeding semantic feedback back).
- **Sandboxed execution:** LLM-generated code runs in a subprocess with a 60s timeout, a dangerous-pattern blocklist, and a **stripped environment** (no API keys are inherited — verified by an obfuscation test that bypasses the blocklist). This is first-layer safety, not real sandboxing; the production answer is a container with `--network=none`.
- **Provider-agnostic LLM layer:** one env var switches the primary provider (Gemini / DeepSeek / Groq / Cerebras / Mistral / OpenRouter). Multiple keys per provider rotate automatically on quota exhaustion, then the chain falls through to the next *provider* entirely — each provider is an independent free-tier quota pool, so adding providers multiplies daily capacity far more than adding more keys to one. Transient errors (429s, dropped connections, 5xx) retry with exponential backoff; a per-key circuit breaker honors the provider's own retry-after hint instead of re-burning backoff on every call.

## Tech stack

Python 3.11 · LangGraph · OpenAI SDK (pointed at Gemini/DeepSeek/Groq) · pandas · matplotlib · scipy · Streamlit

## Setup

```bash
git clone <this repo> && cd insightcrew
python -m venv venv
source venv/Scripts/activate        # Windows Git Bash (use venv/bin/activate on Linux/Mac)
pip install -r requirements.txt

# configure keys (never committed — .env is gitignored)
cat > .env << 'EOF'
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_key_here
# optional extras: GEMINI_API_KEY_2, GEMINI_API_KEY_3 rotate on quota exhaustion
DEEPSEEK_API_KEY=
EOF

# dataset for the demo + benchmark (not redistributed in this repo):
# download Kaggle's "Superstore Sales Dataset" to eval/data/superstore.csv
```

## Run it

```bash
streamlit run app.py                 # web UI with live agent trace
python test_run.py                   # one full pipeline run in the terminal
python eval/run_eval.py              # 10-question benchmark  -> eval/results.json
python eval/run_eval.py --no-critic  # critic ablation        -> eval/results_no_critic.json
```

Each agent also has a standalone test (`test_planner.py`, `test_cleaner.py`, `test_analyst.py`, `test_critic.py`, `test_visualizer.py`) plus `test_plumbing.py` for the LLM/executor layer.

## Lessons learned (full log in NOTES.md)

1. **Thinking models bill their thoughts against your token budget.** Gemini 3.x on the OpenAI-compat endpoint spends hidden reasoning tokens from `max_tokens`; the spec's 2000-token budget produced truncated, unparseable code. Fix: `reasoning_effort="low"` + a larger budget — confirmed by controlled probes (either lever alone fixed it).
2. **Free-tier quotas are per-model-per-day.** The original dev model allowed 20 requests/day; one pipeline run costs ~15–20 calls. Pick dev models by quota ceiling, not just capability, and let critic/retry loops absorb a cheaper tier's weaker codegen.
3. **Date-format ambiguity is the #1 silent killer in LLM-generated pandas.** Bare `pd.to_datetime` on `DD/MM/YYYY` data locks month-first and crashes (or worse, silently shifts rows across months — our one benchmark miss). Prompts must force explicit format decisions.
4. **An LLM reviewer needs an explicit acceptance criterion.** With only rejection criteria ("be strict"), the Critic rejected every real run — there's always *something* to demand from noisy multi-step evidence. One approve-condition line fixed it without weakening the guard cases.
5. **Retry-on-error belongs to every code-writing agent.** The Visualizer originally ran its script once and ignored failures — two unrelated bugs (date parsing, a pandas API rename) both surfaced as the same silent "zero charts." The Analyst's self-repair pattern, applied there, fixed the class.
6. **`python subdir/script.py` puts the script's dir — not your CWD — on `sys.path`.** The eval harness needed a 2-line bootstrap to make the documented command work.

## Project structure

```
src/
  llm.py          # provider-agnostic ask()/ask_json() + key rotation + backoff
  executor.py     # sandboxed subprocess runner (blocklist + stripped env + timeout)
  state.py        # PipelineState: the shared whiteboard schema
  graph.py        # LangGraph wiring, critic retry routing, ablation build
  agents/         # planner, cleaner, analyst, critic, visualizer, reporter
app.py            # Streamlit UI (live agent trace via graph.stream())
eval/
  questions.json  # 10 questions with pandas-computed ground truths
  run_eval.py     # benchmark harness with LLM judge + --no-critic ablation
```
