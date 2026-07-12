# src/agents/analyst.py
from datetime import date
from src.llm import ask, extract_code
from src.executor import run_code

SYSTEM = """You are a senior data analyst. Write ONE python script for ONE analysis step.
Rules:
- load 'cleaned.csv' with pandas (fall back to encoding='latin1' if needed)
- perform ONLY this step's analysis
- if the USER'S QUESTION, the step, or feedback names a specific entity (a channel,
  department, region, product, etc.), your code MUST filter to that exact entity
  before aggregating - do not aggregate across all entities and label the result
  with the entity's name. The question's scope applies to EVERY step, even steps
  whose own wording doesn't repeat the entity.
- if reviewer feedback names a specific statistical method (e.g. "logistic
  regression", "ANOVA", "regression controlling for X"), your code MUST literally
  implement that exact method - do not substitute a different analysis that merely
  reaches a similarly-worded conclusion
- print every finding as a labeled value, e.g. print("march_drop_pct:", value)
- for statistics use scipy/statsmodels/pandas built-ins and print p-values where relevant
- do NOT claim causation; compute and print evidence only
- when parsing dates: NEVER call bare pd.to_datetime(col). Check the sample
  values; if the first component can exceed 12 it is day-first. Use
  pd.to_datetime(col, format='mixed', dayfirst=True/False per the samples),
  with errors='coerce' as a last resort (and report how many values failed).
Output ONLY python code."""

MAX_CODE_ATTEMPTS = 3


def _run_step(step: str, feedback: str, run_dir: str, schema: str,
              question: str) -> dict:
    prompt = (f"User's question (the scope for EVERY step): {question}\n"
              f"Analysis step: {step}\n"
              f"Today's date: {date.today().isoformat()} "
              f"(do not treat dataset dates before this as 'future')")
    if schema:
        prompt += f"\n\nSchema of cleaned.csv (the file you must load):\n{schema}"
    if feedback:
        prompt += (
            f"\n\nA reviewer rejected the previous analysis for this step. "
            f"Their feedback is below - if it names a specific method, your code "
            f"MUST implement that exact method, not an approximation:\n{feedback}"
        )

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
    question = state.get("question", "")
    results = [_run_step(step, feedback, state["run_dir"], schema, question)
               for step in state["plan"]]
    return {"results": results}
