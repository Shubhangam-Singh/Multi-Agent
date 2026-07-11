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
