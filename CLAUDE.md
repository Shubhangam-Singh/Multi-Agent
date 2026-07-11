# InsightCrew — Project Rules

## What this project is
A 6-agent autonomous data-analysis system (LangGraph + provider-agnostic LLM
layer). The COMPLETE specification, including full code for every file, lives
in `INSIGHTCREW_FULL_GUIDE.md` in this repo root. That file is the single
source of truth.

## Non-negotiable rules
1. NEVER deviate from the architecture in INSIGHTCREW_FULL_GUIDE.md without
   asking me first and getting explicit approval. This includes: the
   PipelineState schema, the retry caps (MAX_RETRIES=2 outer,
   MAX_CODE_ATTEMPTS=3 inner), the executor blocklist approach, the agent
   SYSTEM prompts, and the graph routing logic. These are deliberate,
   interview-defended design decisions — not suggestions.
2. Use the BUDGET LLM layer: the OpenAI SDK pointed at Gemini/DeepSeek/Groq
   via `LLM_PROVIDER` env var (the `src/llm.py` in the spec). Do NOT use the
   anthropic SDK for the agents themselves.
3. NEVER read, print, log, or commit `.env` or any API key. `.gitignore`
   must exclude `.env`, `venv/`, `workspace/`, `__pycache__/` from the very
   first commit.
4. Work in PHASES (defined in the master prompt). STOP at the end of every
   phase and wait for my verification before continuing. Never skip ahead.
5. After each phase passes its test: `git add` the phase's files and commit
   with a descriptive message. One commit per phase minimum.
6. Environment is Windows 11 + Git Bash (not Ubuntu). Venv lives at
   `./venv`, activated with `source venv/Scripts/activate` (Windows venv
   layout — `Scripts/`, not `bin/`). Activate it before any pip/python
   command. Use `python3` (3.11.x) for the venv to match the spec's tested
   version.
7. If any test fails: show me the full error, your diagnosis, and your
   proposed fix BEFORE applying it.
8. Do not install packages beyond requirements.txt without asking.
9. Do not create files not listed in the spec (except NOTES.md, README.md).
10. Keep a NOTES.md log: every non-obvious failure you hit and how it was
    fixed, one line each. This is my interview material.
11. Git identity for local commits in this repo: user.name
    "Shubhangam-Singh", user.email "shubhangam2005singh@gmail.com" (set via
    local `git config`, never `--global`). Never `git push` unless I
    explicitly ask.

## Verification commands
- Plumbing: `python test_plumbing.py`
- Each agent: its standalone test file (test_planner.py, test_cleaner.py, ...)
- Full pipeline: `python test_run.py`
- UI: `streamlit run app.py` (I verify manually in browser)
