# InsightCrew — Complete Build Guide (From Absolute Scratch)

**A multi-agent data analysis system.** Upload a CSV, ask a question in plain English, and a team of 6 AI agents produces a full analysis report with charts, evidence, and honest limitations.

This document is fully self-contained. Follow it top to bottom. Every file's complete code is here, every command is here, and every piece has a test so you know it works before moving on.

- **Stack:** Python 3.11+ · LangGraph · OpenAI SDK (pointed at Gemini/DeepSeek) · pandas · matplotlib · Streamlit
- **Cost:** ₹0 for development (Gemini free tier), under ₹500 total (DeepSeek for the final benchmark)
- **Hardware:** Any laptop. No GPU needed. (See "Do I need a GPU" below.)
- **Time:** ~3 weeks part-time

---

## Table of contents

1. How the system works (the mental model)
2. Do I need a GPU? (No — here's why)
3. The 6 agents and what each does
4. STEP 1 — Get API keys
5. STEP 2 — Project skeleton
6. STEP 3 — The plumbing: `llm.py` + `executor.py`
7. STEP 4 — Shared state: `state.py`
8. STEP 5 — Planner agent
9. STEP 6 — Cleaner agent
10. STEP 7 — Analyst agent
11. STEP 8 — Critic agent (the heart)
12. STEP 9 — Visualizer agent
13. STEP 10 — Reporter agent
14. STEP 11 — Wiring the graph
15. STEP 12 — End-to-end smoke test
16. STEP 13 — Streamlit UI
17. STEP 14 — Evaluation (your resume numbers)
18. STEP 15 — Deploy
19. Full troubleshooting guide
20. Interview prep — the 5 questions
21. Resume bullet

---

## 1. How the system works (the mental model)

Think of it like a real data science team working on a shared whiteboard:

- You give the team a **CSV file** and a **question** ("Why did sales drop in March?").
- A **Planner** breaks the question into steps and writes them on the whiteboard.
- A **Cleaner** fixes the messy data and notes what it changed.
- An **Analyst** does each step — writes real Python, runs it, writes the numbers on the whiteboard.
- A **Critic** reads everything and asks "does this actually answer the question, and is the logic sound?" If not, it sends the Analyst back with a specific fix.
- Once the Critic approves, a **Visualizer** draws the right charts and a **Reporter** writes the final summary.

The "whiteboard" is a Python dictionary called **state**. Agents never talk to each other directly — every agent reads from state and writes back to state. That single design choice is what makes the whole thing debuggable: at any point you can print the state and see exactly what happened.

**Where the AI actually runs:** Not on your laptop. The AI models (Gemini/DeepSeek) run on their company's servers. Your laptop sends text over the internet and gets text back. Your laptop's real job is running Python, pandas, and drawing charts — all normal CPU work.

---

## 2. Do I need a GPU?

**No.** Your personal laptop is completely enough. Here's the reasoning:

Your laptop never runs the AI model's math. That happens in the cloud. Your machine does four things, all light CPU work:
1. Runs Python and the LangGraph orchestration
2. Runs pandas on your CSV (megabytes, not gigabytes)
3. Draws charts with matplotlib
4. Serves a local web page (Streamlit)

You would only need a GPU if you wanted to *run the model itself* on your own machine (e.g. Ollama) or *train/fine-tune* a model. This project does neither. An 8 GB RAM laptop with 2 GB free disk and internet is plenty.

---

## 3. The 6 agents and what each does

| # | Agent | Job | Can send work backwards? |
|---|-------|-----|--------------------------|
| 1 | Planner | Breaks the question into an ordered checklist of steps | No |
| 2 | Cleaner | Profiles data, fixes nulls/types/duplicates, logs every change | No |
| 3 | Analyst | Writes + runs Python for each step, self-repairs on crashes | No |
| 4 | Critic | Verifies relevance, logic, and numbers; rejects with a reason | **Yes** |
| 5 | Visualizer | Picks the right chart type and generates PNGs | No |
| 6 | Reporter | Assembles the final markdown report with limitations | No |

Only the Critic can push work backwards. Everyone else moves forward. That is what makes this a *system*, not just a chain of prompts.

---

## STEP 1 — Get API keys

**Goal:** Two working API keys. Cost today: ₹0.

### 1A. Gemini key (free development key)

1. Go to `aistudio.google.com`, sign in with a personal Google account.
2. Click **Get API key** → **Create API key**. Accept the default Cloud project if asked.
3. Copy the key (looks like `AIzaSy...`). No credit card needed.

### 1B. DeepSeek key (cheap key, used only for the final benchmark)

1. Go to `platform.deepseek.com`, sign up.
2. **API Keys** → **Create new API key**. Copy it (looks like `sk-...`, shown only once).
3. **Billing** → top up ~$2. If your Indian card is rejected, skip this today — Gemini covers all development. You only need DeepSeek in Step 14.

### 1C. Store the keys

```bash
mkdir -p ~/projects/insightcrew && cd ~/projects/insightcrew

cat > .env << 'EOF'
LLM_PROVIDER=gemini
GEMINI_API_KEY=paste_your_AIzaSy_key_here
DEEPSEEK_API_KEY=paste_your_sk_key_here_or_leave_blank
EOF

cat > .gitignore << 'EOF'
venv/
.env
workspace/
__pycache__/
*.pyc
eval/results.json
EOF

chmod 600 .env
```

The `.gitignore` on day one is non-negotiable — a leaked key on GitHub gets scraped by bots within minutes.

### 1D. Verify the keys work

```bash
python3 -m venv venv && source venv/bin/activate
pip install openai python-dotenv
```

Create `test_keys.py`:

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

print("Testing Gemini...")
g = OpenAI(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=os.environ["GEMINI_API_KEY"],
)
r = g.chat.completions.create(
    model="gemini-2.5-flash",
    messages=[{"role": "user", "content": "Reply with exactly: GEMINI OK"}],
)
print(r.choices[0].message.content)

if os.getenv("DEEPSEEK_API_KEY"):
    print("Testing DeepSeek...")
    d = OpenAI(base_url="https://api.deepseek.com",
               api_key=os.environ["DEEPSEEK_API_KEY"])
    r = d.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": "Reply with exactly: DEEPSEEK OK"}],
    )
    print(r.choices[0].message.content)
else:
    print("DeepSeek key blank — skipping (fine for now)")
```

Run it:

```bash
python test_keys.py
```

**Done when:** you see `GEMINI OK` (and optionally `DEEPSEEK OK`).

---

## STEP 2 — Project skeleton

**Goal:** Full folder structure, all dependencies installed, first git commit.

### 2A. Create folders and empty files

```bash
cd ~/projects/insightcrew
source venv/bin/activate

mkdir -p src/agents eval/data workspace

touch src/__init__.py src/agents/__init__.py
touch src/state.py src/executor.py src/llm.py src/graph.py
touch src/agents/planner.py src/agents/cleaner.py src/agents/analyst.py
touch src/agents/critic.py src/agents/visualizer.py src/agents/reporter.py
touch app.py eval/run_eval.py eval/questions.json
```

The `__init__.py` files make `src` and `src.agents` importable — without them you get `ModuleNotFoundError`.

### 2B. Install dependencies

```bash
cat > requirements.txt << 'EOF'
langgraph>=0.2.0
langchain-core>=0.3.0
openai>=1.40
pandas>=2.2
matplotlib>=3.9
scipy>=1.13
streamlit>=1.38
python-dotenv>=1.0
openpyxl>=3.1
EOF

pip install -r requirements.txt
```

### 2C. Verify imports

```bash
python -c "import langgraph, langchain_core, openai, pandas, matplotlib, scipy, streamlit; print('ALL IMPORTS OK')"
```

### 2D. First git commit

```bash
git init
git add .
git status   # <-- CHECK: .env must NOT appear in this list
git commit -m "Project skeleton: folders, dependencies"
```

If `.env` appears in `git status`, stop and fix `.gitignore` before committing.

### 2E. Get the practice dataset

Download **"Superstore Sales Dataset"** from Kaggle, save as `eval/data/superstore.csv`, then inspect it:

```bash
python -c "
import pandas as pd
df = pd.read_csv('eval/data/superstore.csv', encoding='latin1')
print(df.shape)
print(df.dtypes)
print(df.head(3))
"
```

Note: Superstore needs `encoding='latin1'`, and the date column loads as a string — exactly the kind of thing your Cleaner will fix.

**Done when:** structure is correct, `ALL IMPORTS OK` prints, first commit exists without `.env`, and the CSV loads.

---

## STEP 3 — The plumbing: `llm.py` + `executor.py`

**Goal:** One helper to call the AI, one helper to run AI-written code safely. Do NOT write any agent until both of these pass their tests.

### 3A. `src/llm.py` — provider-agnostic LLM helper

Every agent calls the model through this one file. Switching between Gemini, DeepSeek, and Groq is a single env variable because all three expose OpenAI-compatible endpoints.

```python
# src/llm.py
import os
import json
import re
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

PROVIDERS = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.5-flash",
        "key_env": "GEMINI_API_KEY",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-chat",
        "key_env": "DEEPSEEK_API_KEY",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "key_env": "GROQ_API_KEY",
    },
}

_P = PROVIDERS[os.getenv("LLM_PROVIDER", "gemini")]
_client = OpenAI(base_url=_P["base_url"], api_key=os.environ[_P["key_env"]])


def ask(system: str, user: str, max_tokens: int = 2000) -> str:
    """Plain text call. Used by agents that return code or prose."""
    resp = _client.chat.completions.create(
        model=_P["model"],
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return resp.choices[0].message.content


def _strip_fences(text: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` wrappers that models love to add."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def ask_json(system: str, user: str, max_tokens: int = 2000, retries: int = 2):
    """JSON call with self-repair. Cheaper models often mangle JSON, so we retry
    by feeding the parse error back to the model."""
    sys = system + "\nRespond with ONLY valid JSON. No markdown fences, no prose."
    last_err = ""
    for attempt in range(retries + 1):
        prompt = user if attempt == 0 else (
            f"{user}\n\nYour previous reply could not be parsed as JSON.\n"
            f"Error: {last_err}\nReturn ONLY valid JSON this time."
        )
        raw = ask(sys, prompt, max_tokens)
        try:
            return json.loads(_strip_fences(raw))
        except json.JSONDecodeError as e:
            last_err = str(e)
    raise ValueError(f"Could not get valid JSON after {retries + 1} tries. "
                     f"Last error: {last_err}")


def extract_code(text: str) -> str:
    """Agents sometimes wrap code in ```python fences despite instructions.
    Pull the code out cleanly."""
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    return (m.group(1) if m else text).strip()
```

Also add `extract_code` (above) — the Cleaner, Analyst, and Visualizer will use it to strip stray fences from generated code.

### 3B. `src/executor.py` — sandboxed code runner

Agents write pandas code; this runs it in a separate process, in an isolated folder, with a timeout. **Never** `exec()` model-written code in your main process.

```python
# src/executor.py
import subprocess
import sys
import uuid
from pathlib import Path

TIMEOUT_S = 60

# First-layer safety: block obviously dangerous operations.
# This is NOT real sandboxing (see interview note in the guide) — the production
# answer is Docker with --network=none and a read-only mount.
BANNED = (
    "os.system", "subprocess", "shutil.rmtree", "requests", "urllib",
    "socket", "eval(", "exec(", "__import__", "open('/", 'open("/',
    "os.remove", "os.rmdir", "pathlib.Path('/", 'pathlib.Path("/',
)


def run_code(code: str, run_dir: str) -> dict:
    """Execute python inside run_dir. Returns {status, stdout, stderr}."""
    for pattern in BANNED:
        if pattern in code:
            return {"status": "error", "stdout": "",
                    "stderr": f"Blocked dangerous pattern: {pattern}"}

    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    script = run_path / f"cell_{uuid.uuid4().hex[:8]}.py"
    script.write_text(code, encoding="utf-8")

    try:
        proc = subprocess.run(
            [sys.executable, script.name],
            cwd=run_dir,                 # relative paths resolve inside run_dir
            capture_output=True,
            text=True,
            timeout=TIMEOUT_S,
        )
        status = "ok" if proc.returncode == 0 else "error"
        return {
            "status": status,
            "stdout": proc.stdout[-8000:],   # cap so we don't blow the context
            "stderr": proc.stderr[-4000:],
        }
    except subprocess.TimeoutExpired:
        return {"status": "error", "stdout": "",
                "stderr": f"Timed out after {TIMEOUT_S}s"}
```

### 3C. Test the plumbing

Create `test_plumbing.py` in the project root:

```python
from src.llm import ask, ask_json, extract_code
from src.executor import run_code

# 1. LLM text call
print("1.", ask("You are terse.", "Reply with exactly: LLM OK"))

# 2. LLM JSON call
out = ask_json("You output JSON.", 'Return {"status": "JSON OK"}')
print("2.", out)

# 3. Code extraction
code = extract_code("Here you go:\n```python\nprint('hi')\n```")
print("3. extracted:", repr(code))

# 4. Executor success
r = run_code("print(2 + 2)", "workspace")
print("4.", r)

# 5. Executor blocks danger
r = run_code("import os; os.system('ls')", "workspace")
print("5.", r)
```

Run it from the project root (important — so `src` is importable):

```bash
cd ~/projects/insightcrew
python test_plumbing.py
```

**Done when:** call 1 prints `LLM OK`, call 2 prints a dict with `JSON OK`, call 4 returns `status: ok` and `stdout: '4\n'`, and call 5 returns `status: error` with a "Blocked" message.

Commit:

```bash
git add src/llm.py src/executor.py && git commit -m "Add LLM helper and sandboxed executor"
```

---

## STEP 4 — Shared state: `state.py`

**Goal:** Define the whiteboard. This is the single most important design file.

```python
# src/state.py
from typing import TypedDict, Literal


class AnalysisStep(TypedDict):
    step: str                 # plan step text
    code: str                 # python the analyst wrote
    output: str               # captured stdout (numbers, tables)
    status: Literal["ok", "error", "skipped"]


class PipelineState(TypedDict):
    # -- inputs --
    question: str             # user's plain-English question
    file_path: str            # path to uploaded CSV/XLSX
    run_dir: str              # per-run scratch folder

    # -- planner output --
    schema_summary: str       # columns, dtypes, sample rows
    plan: list[str]           # ordered checklist of steps

    # -- cleaner output --
    cleaned_path: str         # path to cleaned csv
    cleaning_log: list[str]   # human-readable list of every fix

    # -- analyst output --
    results: list[AnalysisStep]

    # -- critic output --
    verdict: Literal["approved", "rejected", ""]
    critic_feedback: str      # specific rejection reason for the analyst
    retry_count: int          # cap enforced by graph routing

    # -- output stages --
    charts: list[str]         # PNG file paths
    report: str               # final markdown report
```

Two rules baked into the design:
- Only the Critic writes `verdict`; only the graph reads it to route. The Critic has an opinion, not control flow.
- `retry_count` lives in state, so the *graph* enforces the retry cap — no agent can loop forever.

**Test it:**

```bash
python -c "from src.state import PipelineState, AnalysisStep; print('state OK')"
```

Commit:

```bash
git add src/state.py && git commit -m "Add shared state schema"
```

---

## STEP 5 — Planner agent

**Goal:** Turn the question + schema into an ordered plan. Reads the schema only (never the full data — token discipline).

```python
# src/agents/planner.py
import pandas as pd
from src.llm import ask_json

SYSTEM = """You are the planning lead of a data analysis team.
Given a user question and a dataset schema, produce a step-by-step analysis plan.
Rules:
- 3 to 6 steps, each a single concrete analysis action
- steps must be executable with pandas/matplotlib on THIS dataset only
- if the question implies comparison over time, include a seasonality/baseline check
- the final step must directly answer the user's question
Return JSON: {"plan": ["step 1", "step 2", ...]}"""


def _read_any(file_path: str) -> pd.DataFrame:
    if file_path.endswith((".xlsx", ".xls")):
        return pd.read_excel(file_path)
    # latin1 is a safe default that reads most messy CSVs
    try:
        return pd.read_csv(file_path)
    except UnicodeDecodeError:
        return pd.read_csv(file_path, encoding="latin1")


def summarize_schema(file_path: str) -> str:
    df = _read_any(file_path)
    lines = [f"Rows: {len(df)}, Columns: {len(df.columns)}"]
    for col in df.columns:
        samples = df[col].dropna().head(3).tolist()
        lines.append(f"- {col} ({df[col].dtype}), "
                     f"{df[col].isna().sum()} nulls, sample: {samples}")
    return "\n".join(lines)


def planner_node(state) -> dict:
    schema = summarize_schema(state["file_path"])
    out = ask_json(
        SYSTEM,
        f"Question: {state['question']}\n\nDataset schema:\n{schema}",
    )
    return {"schema_summary": schema, "plan": out["plan"]}
```

**Test it standalone.** Create `test_planner.py`:

```python
from src.agents.planner import planner_node

state = {
    "question": "Why did sales drop in a particular month?",
    "file_path": "eval/data/superstore.csv",
}
out = planner_node(state)
print("SCHEMA:\n", out["schema_summary"][:400])
print("\nPLAN:")
for i, step in enumerate(out["plan"], 1):
    print(f"  {i}. {step}")
```

```bash
python test_planner.py
```

**Done when:** you get a sensible 3–6 step plan printed. Read it — does it make sense for the question? If the plan is vague, tighten the SYSTEM prompt.

Commit:

```bash
git add src/agents/planner.py && git commit -m "Add planner agent"
```

---

## STEP 6 — Cleaner agent

**Goal:** Profile the data, write cleaning code, run it, log every change. Degrades gracefully — if cleaning fails, continue on raw data and say so.

```python
# src/agents/cleaner.py
from pathlib import Path
from src.llm import ask, extract_code
from src.executor import run_code

SYSTEM = """You are a data cleaning specialist. You receive a dataset schema with
null counts and samples. Write ONE python script that:
1. loads the file (name given below) with pandas; if a plain read_csv fails,
   fall back to encoding='latin1'
2. fixes ONLY what is needed: wrong dtypes (dates stored as text, numbers as text),
   duplicate rows, impossible values (negative quantities, future dates)
3. prints one line per fix, exactly: LOG: <what you did and how many rows>
4. saves the result to 'cleaned.csv' in the current directory (index=False)
Output ONLY the python code."""


def cleaner_node(state) -> dict:
    file_name = Path(state["file_path"]).name
    raw = ask(SYSTEM,
              f"File: {file_name}\n\nSchema:\n{state['schema_summary']}")
    code = extract_code(raw)
    result = run_code(code, state["run_dir"])

    log = [ln[len("LOG: "):] for ln in result["stdout"].splitlines()
           if ln.startswith("LOG:")]

    cleaned = Path(state["run_dir"]) / "cleaned.csv"
    if result["status"] != "ok" or not cleaned.exists():
        log.append(f"Cleaning failed; using raw data. "
                   f"({result['stderr'][:200]})")
        # copy raw to cleaned.csv so downstream agents have a consistent path
        import shutil
        shutil.copy(state["file_path"], cleaned)

    return {"cleaned_path": str(cleaned), "cleaning_log": log or ["No changes needed."]}
```

**Test it.** The Cleaner needs the file inside the run_dir (that's how the real pipeline works), so the test sets that up. Create `test_cleaner.py`:

```python
import shutil, uuid
from pathlib import Path
from src.agents.planner import summarize_schema
from src.agents.cleaner import cleaner_node

run_dir = Path("workspace") / uuid.uuid4().hex[:8]
run_dir.mkdir(parents=True)
src_file = "eval/data/superstore.csv"
local = run_dir / "superstore.csv"
shutil.copy(src_file, local)

state = {
    "file_path": str(local),
    "run_dir": str(run_dir),
    "schema_summary": summarize_schema(str(local)),
}
out = cleaner_node(state)
print("CLEANING LOG:")
for line in out["cleaning_log"]:
    print("  -", line)
print("cleaned file exists:", Path(out["cleaned_path"]).exists())
```

```bash
python test_cleaner.py
```

**Done when:** you see a cleaning log (e.g. "Converted Order Date to datetime", "Removed N duplicate rows") and `cleaned file exists: True`. Open `cleaned.csv` yourself and sanity-check it.

Commit:

```bash
git add src/agents/cleaner.py && git commit -m "Add cleaner agent"
```

---

## STEP 7 — Analyst agent

**Goal:** Execute each plan step in Python. Two loops live here: an inner code-repair loop (crash → fix syntax) and consumption of Critic feedback (semantic fix on re-entry).

```python
# src/agents/analyst.py
from src.llm import ask, extract_code
from src.executor import run_code

SYSTEM = """You are a senior data analyst. Write ONE python script for ONE analysis step.
Rules:
- load 'cleaned.csv' with pandas (fall back to encoding='latin1' if needed)
- perform ONLY this step's analysis
- print every finding as a labeled value, e.g. print("march_drop_pct:", value)
- for statistics use scipy/pandas built-ins and print p-values where relevant
- do NOT claim causation; compute and print evidence only
Output ONLY python code."""

MAX_CODE_ATTEMPTS = 3


def _run_step(step: str, feedback: str, run_dir: str) -> dict:
    prompt = f"Analysis step: {step}"
    if feedback:
        prompt += (f"\n\nA reviewer rejected the previous analysis. "
                   f"Address this specifically: {feedback}")

    last_err = ""
    code = ""
    for attempt in range(MAX_CODE_ATTEMPTS):
        full_prompt = prompt
        if last_err:
            full_prompt += f"\n\nYour previous code failed with:\n{last_err}\nFix it."
        code = extract_code(ask(SYSTEM, full_prompt))
        result = run_code(code, run_dir)
        if result["status"] == "ok":
            return {"step": step, "code": code,
                    "output": result["stdout"], "status": "ok"}
        last_err = result["stderr"]

    return {"step": step, "code": code, "output": last_err, "status": "error"}


def analyst_node(state) -> dict:
    feedback = state.get("critic_feedback", "")
    results = [_run_step(step, feedback, state["run_dir"])
               for step in state["plan"]]
    return {"results": results}
```

**Test it.** The Analyst needs `cleaned.csv` present, so chain from the cleaner. Create `test_analyst.py`:

```python
import shutil, uuid
from pathlib import Path
from src.agents.planner import planner_node, summarize_schema
from src.agents.cleaner import cleaner_node
from src.agents.analyst import analyst_node

run_dir = Path("workspace") / uuid.uuid4().hex[:8]
run_dir.mkdir(parents=True)
local = run_dir / "superstore.csv"
shutil.copy("eval/data/superstore.csv", local)

state = {
    "question": "Which region has the lowest total sales?",
    "file_path": str(local),
    "run_dir": str(run_dir),
}
state.update(planner_node(state))
state.update(cleaner_node(state))
state.update(analyst_node(state))

for r in state["results"]:
    print(f"\n[{r['status']}] {r['step']}")
    print("  output:", r["output"][:300])
```

```bash
python test_analyst.py
```

**Done when:** most steps show `[ok]` with real numbers in the output. Some `[error]` steps are normal early on — that's what the Critic and retry loop handle.

Commit:

```bash
git add src/agents/analyst.py && git commit -m "Add analyst agent with self-repair loop"
```

---

## STEP 8 — Critic agent (the heart)

**Goal:** Independently verify the analysis. This is your standout feature.

```python
# src/agents/critic.py
from src.llm import ask_json

SYSTEM = """You are a skeptical senior data scientist reviewing a junior analyst's work.
You receive: the user's question, the analysis plan, and each step's output.
Check three things:
1. RELEVANCE - does the analysis actually answer the question asked?
2. LOGIC - is correlation presented as causation? are confounders ignored
   (seasonality, holidays, one-off events)? is the sample too small? is a baseline missing?
3. NUMBERS - do the printed values support the implied conclusion? any contradiction?
Be strict but fair. Reject ONLY for flaws that would change the conclusion, and give
ONE specific, actionable fix the analyst can perform with this same dataset.
Return JSON: {"verdict": "approved" | "rejected", "feedback": "<specific reason and fix, or empty string>"}"""


def critic_node(state) -> dict:
    evidence = "\n\n".join(
        f"STEP: {r['step']}\nSTATUS: {r['status']}\nOUTPUT:\n{r['output'][:2000]}"
        for r in state["results"]
    )
    out = ask_json(
        SYSTEM,
        f"User question: {state['question']}\n\n"
        f"Plan: {state['plan']}\n\nEvidence:\n{evidence}",
    )
    return {
        "verdict": out["verdict"],
        "critic_feedback": out.get("feedback", ""),
        "retry_count": state.get("retry_count", 0) + 1,
    }
```

**Test it two ways.** Create `test_critic.py`:

```python
from src.agents.critic import critic_node

# Case A: a deliberately flawed analysis (should be REJECTED)
flawed = {
    "question": "Why did sales drop in March?",
    "plan": ["Compare March sales to February sales"],
    "results": [{
        "step": "Compare March sales to February sales",
        "status": "ok",
        "output": "february_sales: 50000\nmarch_sales: 42000\n"
                  "conclusion: sales dropped because March is a bad month",
    }],
    "retry_count": 0,
}
a = critic_node(flawed)
print("Case A (expect rejected):", a["verdict"])
print("  feedback:", a["critic_feedback"])

# Case B: a sound analysis (should be APPROVED)
sound = {
    "question": "Which region had highest sales?",
    "plan": ["Group sales by region, sort descending"],
    "results": [{
        "step": "Group sales by region",
        "status": "ok",
        "output": "West: 250127\nEast: 210000\nCentral: 150000\nSouth: 140000",
    }],
    "retry_count": 0,
}
b = critic_node(sound)
print("\nCase B (expect approved):", b["verdict"])
```

```bash
python test_critic.py
```

**Done when:** Case A is `rejected` with a feedback line about seasonality/baseline, and Case B is `approved`. If it rejects everything, loosen the prompt; if it approves the flawed one, tighten it. **Log what you change — it's interview gold.**

Commit:

```bash
git add src/agents/critic.py && git commit -m "Add critic agent"
```

---

## STEP 9 — Visualizer agent

**Goal:** Generate the right charts as PNGs. Runs only after the Critic approves.

```python
# src/agents/visualizer.py
from pathlib import Path
from src.llm import ask, extract_code
from src.executor import run_code

SYSTEM = """You are a data visualization specialist. Write ONE python script that:
- imports matplotlib with a non-interactive backend: matplotlib.use('Agg')
- loads 'cleaned.csv' with pandas (fall back to encoding='latin1' if needed)
- creates 1 to 3 matplotlib charts that best show the findings below
- chart choice: trend over time -> line; category comparison -> bar;
  two-variable relationship -> scatter; distribution -> histogram
- each chart MUST have a title, axis labels, and plt.tight_layout()
- save each chart as chart_1.png, chart_2.png ... at dpi=150
- do NOT call plt.show()
Output ONLY python code."""


def visualizer_node(state) -> dict:
    findings = "\n".join(r["output"][:800] for r in state["results"]
                         if r["status"] == "ok")
    code = extract_code(ask(SYSTEM,
                            f"Question: {state['question']}\n\nFindings:\n{findings}"))
    run_code(code, state["run_dir"])
    charts = sorted(str(p) for p in Path(state["run_dir"]).glob("chart_*.png"))
    return {"charts": charts}
```

Note the `matplotlib.use('Agg')` instruction — without a non-interactive backend, matplotlib tries to open a window and crashes in a headless subprocess. This is a real bug you'd otherwise spend an hour on.

**Test it** (chain from analyst). Create `test_visualizer.py`:

```python
import shutil, uuid
from pathlib import Path
from src.agents.planner import planner_node
from src.agents.cleaner import cleaner_node
from src.agents.analyst import analyst_node
from src.agents.visualizer import visualizer_node

run_dir = Path("workspace") / uuid.uuid4().hex[:8]
run_dir.mkdir(parents=True)
local = run_dir / "superstore.csv"
shutil.copy("eval/data/superstore.csv", local)

state = {"question": "Which region had the highest sales?",
         "file_path": str(local), "run_dir": str(run_dir)}
state.update(planner_node(state))
state.update(cleaner_node(state))
state.update(analyst_node(state))
state.update(visualizer_node(state))

print("charts generated:", state["charts"])
```

```bash
python test_visualizer.py
```

**Done when:** it prints one or more `chart_*.png` paths. Open them and check they're sensible.

Commit:

```bash
git add src/agents/visualizer.py && git commit -m "Add visualizer agent"
```

---

## STEP 10 — Reporter agent

**Goal:** Assemble the final markdown report, including the honest limitations section.

```python
# src/agents/reporter.py
from src.llm import ask

SYSTEM = """You are writing the final analysis report for a business user.
Use this markdown structure exactly:

## Answer
(direct answer to the question, one short paragraph, include the key numbers)

## Key findings
(3-5 bullets, each with its supporting number)

## How we know
(brief description of the analysis performed)

## Data cleaning performed
(reproduce the cleaning log as bullets)

## Limitations
(honest caveats: data coverage, sample size, correlation vs causation)

Do not invent numbers. Use only values present in the evidence."""


def reporter_node(state) -> dict:
    evidence = "\n\n".join(
        f"{r['step']}:\n{r['output'][:1500]}"
        for r in state["results"] if r["status"] == "ok"
    )
    report = ask(
        SYSTEM,
        f"Question: {state['question']}\n\n"
        f"Cleaning log: {state['cleaning_log']}\n\n"
        f"Evidence:\n{evidence}",
        max_tokens=3000,
    )
    return {"report": report}
```

The **Limitations** section is deliberate — it demonstrates statistical honesty and is the section interviewers consistently notice.

We'll test the Reporter as part of the full pipeline in Step 12 (it needs the whole chain).

Commit:

```bash
git add src/agents/reporter.py && git commit -m "Add reporter agent"
```

---

## STEP 11 — Wiring the graph

**Goal:** Connect all six agents in LangGraph with the Critic retry loop. This is where it becomes a *system*.

```python
# src/graph.py
from langgraph.graph import StateGraph, START, END
from src.state import PipelineState
from src.agents.planner import planner_node
from src.agents.cleaner import cleaner_node
from src.agents.analyst import analyst_node
from src.agents.critic import critic_node
from src.agents.visualizer import visualizer_node
from src.agents.reporter import reporter_node

MAX_RETRIES = 2


def route_after_critic(state: PipelineState) -> str:
    """The graph — not any agent — decides whether to retry."""
    if state["verdict"] == "rejected" and state["retry_count"] <= MAX_RETRIES:
        return "analyst"        # send back with feedback
    return "visualizer"          # approved, or retry budget exhausted


def build_graph():
    g = StateGraph(PipelineState)
    g.add_node("planner", planner_node)
    g.add_node("cleaner", cleaner_node)
    g.add_node("analyst", analyst_node)
    g.add_node("critic", critic_node)
    g.add_node("visualizer", visualizer_node)
    g.add_node("reporter", reporter_node)

    g.add_edge(START, "planner")
    g.add_edge("planner", "cleaner")
    g.add_edge("cleaner", "analyst")
    g.add_edge("analyst", "critic")
    g.add_conditional_edges(
        "critic", route_after_critic,
        {"analyst": "analyst", "visualizer": "visualizer"},
    )
    g.add_edge("visualizer", "reporter")
    g.add_edge("reporter", END)
    return g.compile()


def run_pipeline(question: str, file_path: str, run_dir: str) -> PipelineState:
    graph = build_graph()
    initial: PipelineState = {
        "question": question, "file_path": file_path, "run_dir": run_dir,
        "schema_summary": "", "plan": [], "cleaned_path": "",
        "cleaning_log": [], "results": [], "verdict": "",
        "critic_feedback": "", "retry_count": 0, "charts": [], "report": "",
    }
    return graph.invoke(initial)
```

Even when the retry budget is exhausted, the pipeline still produces a report — the Limitations section covers the gap. Systems that always terminate with something useful demo far better than ones that error out.

Commit:

```bash
git add src/graph.py && git commit -m "Wire agents into LangGraph with retry loop"
```

---

## STEP 12 — End-to-end smoke test

**Goal:** Run the whole pipeline once and read a full report.

Create `test_run.py`:

```python
import shutil, uuid
from pathlib import Path
from src.graph import run_pipeline

run_dir = Path("workspace") / uuid.uuid4().hex[:8]
run_dir.mkdir(parents=True)
local = run_dir / "superstore.csv"
shutil.copy("eval/data/superstore.csv", local)

final = run_pipeline(
    "Why did sales change over time, and which category drove it?",
    str(local), str(run_dir),
)

print("=" * 60)
print("PLAN:", final["plan"])
print("VERDICT:", final["verdict"], "| retries:", max(final["retry_count"] - 1, 0))
print("CHARTS:", final["charts"])
print("=" * 60)
print(final["report"])
```

```bash
python test_run.py
```

**Done when:** you get a complete markdown report with Answer, Key findings, Cleaning performed, and Limitations sections, plus chart paths. **This is the moment the project is alive.** Record a short screen capture — it's your demo.

Commit:

```bash
git add test_run.py && git commit -m "Add end-to-end smoke test"
```

---

## STEP 13 — Streamlit UI

**Goal:** A web interface where you upload, ask, watch agents work live, and read the report.

```python
# app.py
import uuid
from pathlib import Path
import streamlit as st
from src.graph import build_graph
from src.state import PipelineState

st.set_page_config(page_title="InsightCrew", layout="wide")
st.title("InsightCrew — your AI data science team")
st.caption("Upload data, ask a question, and six agents produce a full analysis.")

file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])
question = st.text_input(
    "Ask a question about your data",
    placeholder="Why did sales change over time?",
)

if st.button("Analyze", type="primary") and file and question:
    run_dir = Path("workspace") / uuid.uuid4().hex[:8]
    run_dir.mkdir(parents=True)
    fpath = run_dir / file.name
    fpath.write_bytes(file.getbuffer())

    initial: PipelineState = {
        "question": question, "file_path": str(fpath), "run_dir": str(run_dir),
        "schema_summary": "", "plan": [], "cleaned_path": "",
        "cleaning_log": [], "results": [], "verdict": "",
        "critic_feedback": "", "retry_count": 0, "charts": [], "report": "",
    }

    graph = build_graph()
    status = st.status("Agents working...", expanded=True)
    final = dict(initial)

    # stream node-by-node so the user watches each agent finish
    for update in graph.stream(initial):
        for node, delta in update.items():
            status.write(f"Finished: {node}")
            final.update(delta)
    status.update(label="Analysis complete", state="complete")

    st.markdown(final["report"])

    if final["charts"]:
        cols = st.columns(len(final["charts"]))
        for col, chart in zip(cols, final["charts"]):
            col.image(chart)

    with st.expander("Agent trace (plan, cleaning log, critic verdict)"):
        st.write("**Plan:**", final["plan"])
        st.write("**Cleaning log:**", final["cleaning_log"])
        retries = max(final["retry_count"] - 1, 0) if final["retry_count"] else 0
        st.write("**Critic verdict:**", final["verdict"], "| retries:", retries)
```

Run it:

```bash
streamlit run app.py
```

It opens `http://localhost:8501` in your browser. Upload `superstore.csv`, type a question, click Analyze, and watch each agent tick off in real time.

**Done when:** the UI runs the full pipeline and shows the report + charts. Record a 60-second screen capture here — this is your interview/LinkedIn demo.

Commit:

```bash
git add app.py && git commit -m "Add Streamlit UI with live agent trace"
```

---

## STEP 14 — Evaluation (your resume numbers)

**Goal:** Measure your own system. This is what turns the project from "chatbot wrapper" into a data science project. This is the most important step for placements.

### 14A. Build the benchmark

Take 3–5 Kaggle datasets you understand well. Write ~100 questions where you can compute the ground-truth answer yourself in a notebook first. Format:

```json
// eval/questions.json
[
  {
    "id": 1,
    "dataset": "superstore.csv",
    "question": "Which region had the highest total sales?",
    "ground_truth": "West region, total sales approximately 250,127",
    "type": "factual"
  },
  {
    "id": 2,
    "dataset": "superstore.csv",
    "question": "Which category ran at the lowest profit margin?",
    "ground_truth": "Furniture, driven by heavy discounting on tables",
    "type": "diagnostic"
  }
]
```

Start with 10 questions to validate the harness, then expand to 100.

### 14B. The eval harness

```python
# eval/run_eval.py
import json, shutil, uuid, time
from pathlib import Path
from src.graph import run_pipeline
from src.llm import ask_json

JUDGE = """You are grading a data analysis answer against ground truth.
Score "correct" if the answer's core claim and key numbers (within 2% tolerance)
match the ground truth. Otherwise "incorrect".
Return JSON: {"score": "correct" | "incorrect", "reason": "<one line>"}"""


def main():
    questions = json.loads(Path("eval/questions.json").read_text())
    results = []

    for q in questions:
        run_dir = Path("workspace") / f"eval_{q['id']}_{uuid.uuid4().hex[:6]}"
        run_dir.mkdir(parents=True)
        local = run_dir / q["dataset"]
        shutil.copy(Path("eval/data") / q["dataset"], local)

        t0 = time.time()
        final = run_pipeline(q["question"], str(local), str(run_dir))
        elapsed = round(time.time() - t0, 1)

        grade = ask_json(
            JUDGE,
            f"Question: {q['question']}\n"
            f"Ground truth: {q['ground_truth']}\n"
            f"System answer:\n{final['report'][:3000]}",
        )
        results.append({
            **q,
            "verdict": final["verdict"],
            "retries": max(final["retry_count"] - 1, 0),
            "seconds": elapsed,
            "score": grade["score"],
            "reason": grade["reason"],
        })
        print(f"Q{q['id']}: {grade['score']} ({elapsed}s)")

    correct = sum(r["score"] == "correct" for r in results)
    total = len(results)
    print(f"\nAccuracy: {correct}/{total} = {correct / total:.0%}")
    Path("eval/results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
```

Switch to the cheap provider for the full run (edit `.env`): `LLM_PROVIDER=deepseek`. Then:

```bash
python eval/run_eval.py
```

### 14C. The two experiments that generate your headline numbers

**Experiment 1 — Critic ablation.** Temporarily bypass the Critic to prove its value. In `src/graph.py`, add a no-critic build:

```python
def build_graph_no_critic():
    g = StateGraph(PipelineState)
    g.add_node("planner", planner_node)
    g.add_node("cleaner", cleaner_node)
    g.add_node("analyst", analyst_node)
    g.add_node("visualizer", visualizer_node)
    g.add_node("reporter", reporter_node)
    g.add_edge(START, "planner")
    g.add_edge("planner", "cleaner")
    g.add_edge("cleaner", "analyst")
    g.add_edge("analyst", "visualizer")   # skip critic entirely
    g.add_edge("visualizer", "reporter")
    g.add_edge("reporter", END)
    return g.compile()
```

Run the benchmark with each build. The accuracy difference IS your headline:
*"The critic agent improved end-to-end accuracy from X% to Y% (ablation study)."*

**Experiment 2 — Judge calibration.** Manually grade 30 random judge decisions yourself. Report agreement:
*"The LLM judge agreed with human grading on N/30 samples (Z%)."*
This one line signals you understand evaluation methodology — most candidates don't.

**Optional Experiment 3 — cost/accuracy across providers.** Run the benchmark on Gemini vs DeepSeek and put a small table in your README: accuracy, avg seconds, approx cost per run. This makes the project look research-grade.

Commit:

```bash
git add eval/ src/graph.py && git commit -m "Add evaluation harness and critic ablation"
```

---

## STEP 15 — Deploy + README

### 15A. README

Your README must contain, in order: a one-line description, an architecture diagram (the pipeline flow), a GIF of the live demo, your measured metrics (accuracy, critic improvement, judge agreement), the tech stack, and setup instructions. The metrics are what recruiters scan for.

### 15B. Deploy free

Two easy options:

**Streamlit Community Cloud:** push to a public GitHub repo, go to `share.streamlit.io`, connect the repo, set `app.py` as the entry point, and add your API key in the Secrets settings (never commit it).

**Hugging Face Spaces:** create a new Space (Streamlit SDK), push your code, add the API key as a Space secret.

For the public demo, use the Gemini free tier key so visitor usage stays free, and consider adding a small rate limit or a "demo mode" with a preloaded dataset.

Commit and push:

```bash
git add README.md && git commit -m "Add README with metrics and demo"
git push
```

---

## 19. Full troubleshooting guide

| Symptom | Cause | Fix |
|---------|-------|-----|
| `ModuleNotFoundError: No module named 'src'` | Running from wrong directory | Always run from project root `~/projects/insightcrew` |
| `401 API key invalid` | Bad/stale key or stray whitespace | Re-copy the key into `.env`, no spaces |
| `404 model not found` (Gemini) | Model name changed | Check available models in AI Studio; update the model string in `llm.py` |
| `429 quota exceeded` | Free-tier daily limit hit | Wait, slow down, or switch provider |
| `402 insufficient balance` (DeepSeek) | Top-up didn't clear | Fund the account or fall back to Gemini/Groq |
| `json.JSONDecodeError` in an agent | Cheap model added prose/fences | `ask_json` already retries; if persistent, lower `max_tokens` or simplify the prompt |
| Analyst step always `[error]` | Wrong file path or bad codegen | Print the generated code; check it loads `cleaned.csv` with the right encoding |
| Visualizer produces no PNGs | matplotlib tried to open a window | Ensure the prompt forces `matplotlib.use('Agg')` (already in Step 9) |
| `UnicodeDecodeError` reading CSV | File is latin1, not utf-8 | The readers already fall back to `latin1`; ensure your custom code does too |
| Pipeline hangs | A subprocess is stuck | Executor has a 60s timeout; if a step legitimately needs longer, raise `TIMEOUT_S` |
| Critic rejects everything / approves everything | Prompt too strict / too loose | Tune the SYSTEM prompt; test with the two cases from Step 8 |
| Streamlit shows nothing after Analyze | Exception mid-run | Check the terminal running streamlit for the traceback |

**General debugging habit:** because every agent reads/writes the shared state, you can insert `print(state)` at the top of any node to see exactly what it received. This is the single most useful debugging technique in the whole project.

---

## 20. Interview prep — the 5 questions you WILL be asked

1. **"Why multiple agents instead of one big prompt?"**
   Separation of concerns — each agent has one job and a small, focused context. Critically, the Critic *cannot* be the same call that did the analysis: self-review with the same context is weak; independent review with fresh context catches real flaws. Plus, each agent is independently testable.

2. **"What happens when agents disagree?"**
   The Critic rejects with a specific, actionable reason; the graph routes back to the Analyst with that feedback; there's a hard cap of 2 retries; on exhaustion the pipeline still completes and the Limitations section discloses the unresolved concern.

3. **"How do you stop infinite loops?"**
   Two levels. Inner: the Analyst's code-repair loop is capped at 3 attempts. Outer: the semantic retry loop is capped at 2 and enforced by *graph routing*, not by any agent's judgment. No agent controls its own re-entry.

4. **"Is it safe to run LLM-generated code?"**
   First layer: subprocess isolation, a 60-second timeout, and a dangerous-pattern blocklist. I'm explicit that this is not real sandboxing — the production answer is containerized execution (Docker, `--network=none`, read-only filesystem). I designed for it: the executor is a single function, so swapping the backend touches nothing else.

5. **"How do you know the answers are right?"**
   A 100-question ground-truth benchmark, LLM-judge scoring, human calibration on a 30-sample subset, and a Critic ablation study. Then quote your actual numbers.

---

## 21. Resume bullet (fill in your measured numbers)

> Built InsightCrew, a 6-agent autonomous data-analysis system (LangGraph, provider-agnostic LLM layer) with sandboxed code execution and a critic-driven verification loop; achieved __% accuracy on a 100-question ground-truth benchmark, with the critic agent improving accuracy by __ points (ablation) and __% LLM-judge/human agreement; deployed on Hugging Face Spaces.

---

## Build order recap (pin this)

| Phase | Steps | You have when done |
|-------|-------|--------------------|
| Setup | 1-2 | Keys work, skeleton built, imports pass |
| Plumbing | 3-4 | `ask()`, `run_code()`, and state all work |
| Agents | 5-10 | Each agent tested standalone on Superstore |
| System | 11-12 | Full pipeline produces a report end-to-end |
| Product | 13 | Streamlit demo runs live |
| Science | 14 | Benchmark metrics + ablation done |
| Ship | 15 | Deployed, README with numbers, pushed |

Never move to the next step until the current one passes its test. Keep a `NOTES.md` logging every weird failure and its fix — those specifics are what make interview answers memorable.
