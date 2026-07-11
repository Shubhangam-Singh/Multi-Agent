# src/agents/planner.py
import re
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


_DATE_PAT = re.compile(r"^\s*(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\s*$")


def _date_format_hints(df: pd.DataFrame) -> list[str]:
    """Deterministically detect slash/dash date columns and their day/month
    order by scanning real values (a fact, not an LLM guess). This hint is
    injected into the schema summary so every code-writing agent parses
    dates the same, correct way."""
    hints = []
    for col in df.columns:
        if not pd.api.types.is_string_dtype(df[col]):
            continue
        sample = df[col].dropna().astype(str).head(500)
        if sample.empty:
            continue
        matches = [m for m in (_DATE_PAT.match(v) for v in sample) if m]
        if len(matches) < max(3, int(0.8 * len(sample))):
            continue
        first_max = max(int(m.group(1)) for m in matches)
        second_max = max(int(m.group(2)) for m in matches)
        if first_max > 12 >= second_max:
            desc, dayfirst = "day-first (DD/MM/YYYY)", True
        elif second_max > 12 >= first_max:
            desc, dayfirst = "month-first (MM/DD/YYYY)", False
        else:
            desc, dayfirst = "ambiguous day/month order", True
        hints.append(
            f"DATE FORMAT: column '{col}' holds {desc} dates - parse with "
            f"pd.to_datetime(df['{col}'], format='mixed', dayfirst={dayfirst})"
        )
    return hints


def summarize_schema(file_path: str) -> str:
    df = _read_any(file_path)
    lines = [f"Rows: {len(df)}, Columns: {len(df.columns)}"]
    for col in df.columns:
        samples = df[col].dropna().head(3).tolist()
        lines.append(f"- {col} ({df[col].dtype}), "
                     f"{df[col].isna().sum()} nulls, sample: {samples}")
    lines.extend(_date_format_hints(df))
    return "\n".join(lines)


def planner_node(state) -> dict:
    schema = summarize_schema(state["file_path"])
    out = ask_json(
        SYSTEM,
        f"Question: {state['question']}\n\nDataset schema:\n{schema}",
    )
    return {"schema_summary": schema, "plan": out["plan"]}
