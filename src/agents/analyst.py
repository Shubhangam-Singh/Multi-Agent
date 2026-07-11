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
- when parsing dates: NEVER call bare pd.to_datetime(col). Check the sample
  values; if the first component can exceed 12 it is day-first. Use
  pd.to_datetime(col, format='mixed', dayfirst=True/False per the samples),
  with errors='coerce' as a last resort (and report how many values failed).
Output ONLY python code."""

MAX_CODE_ATTEMPTS = 3


def _run_step(step: str, feedback: str, run_dir: str, schema: str) -> dict:
    prompt = f"Analysis step: {step}"
    if schema:
        prompt += f"\n\nSchema of cleaned.csv (the file you must load):\n{schema}"
    if feedback:
        prompt += (f"\n\nA reviewer rejected the previous analysis. "
                   f"Address this specifically: {feedback}")

    last_err = ""
    code = ""
    for attempt in range(MAX_CODE_ATTEMPTS):
        full_prompt = prompt
        if last_err:
            full_prompt += f"\n\nYour previous code failed with:\n{last_err}\nFix it."
        code = extract_code(ask(SYSTEM, full_prompt, temperature=0.2))
        result = run_code(code, run_dir)
        if result["status"] == "ok":
            return {"step": step, "code": code,
                    "output": result["stdout"], "status": "ok"}
        last_err = result["stderr"]

    return {"step": step, "code": code, "output": last_err, "status": "error"}


def analyst_node(state) -> dict:
    feedback = state.get("critic_feedback", "")
    schema = state.get("schema_summary", "")
    results = [_run_step(step, feedback, state["run_dir"], schema)
               for step in state["plan"]]
    return {"results": results}
