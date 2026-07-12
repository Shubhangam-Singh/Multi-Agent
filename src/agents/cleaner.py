# src/agents/cleaner.py
from datetime import date
from pathlib import Path
from src.llm import ask, extract_code
from src.executor import run_code
from src.agents.planner import summarize_schema

SYSTEM = """You are a data cleaning specialist. You receive a dataset schema with
null counts and samples. Write ONE python script that:
1. loads the file (name given below) with pandas; if a plain read_csv fails,
   fall back to encoding='latin1'
2. fixes ONLY what is needed: wrong dtypes (dates stored as text, numbers as text),
   duplicate rows, impossible values (negative quantities, dates AFTER the
   "today" date given below - never hardcode your own idea of the current year;
   your training data is older than this dataset may be)
3. prints one line per fix, exactly: LOG: <what you did and how many rows>
4. saves the result to 'cleaned.csv' in the current directory (index=False)
5. when parsing dates: NEVER call bare pd.to_datetime(col). Check the sample
   values; if the first component can exceed 12 it is day-first. Use
   pd.to_datetime(col, format='mixed', dayfirst=True/False per the samples),
   with errors='coerce' as a last resort (and report how many values failed).
6. for missing NUMERIC values: NEVER blindly fill with 0 (it distorts sums and
   averages). Prefer to reconstruct from related columns when the relationship
   is obvious (e.g. Sales = Quantity * unit_price where unit_price is derivable
   from other rows of the same product); otherwise drop the row. State which
   choice you made and why in the LOG line.
Output ONLY the python code."""


def cleaner_node(state) -> dict:
    file_name = Path(state["file_path"]).name
    raw = ask(SYSTEM,
              f"File: {file_name}\nToday's date: {date.today().isoformat()}\n\n"
              f"Schema:\n{state['schema_summary']}",
              temperature=0.2)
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

    # Re-summarize the CLEANED file so downstream agents (analyst, visualizer)
    # see the schema of the data they will actually load, including refreshed
    # date-format hints (cleaning may have normalized dates to ISO).
    try:
        new_schema = summarize_schema(str(cleaned))
    except Exception:
        new_schema = state["schema_summary"]  # fall back to the raw schema

    return {"cleaned_path": str(cleaned), "schema_summary": new_schema,
            "cleaning_log": log or ["No changes needed."]}
