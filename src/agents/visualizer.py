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
- when parsing dates: NEVER call bare pd.to_datetime(col). Check the sample
  values; if the first component can exceed 12 it is day-first. Use
  pd.to_datetime(col, format='mixed', dayfirst=True/False per the samples),
  with errors='coerce' as a last resort (and report how many values failed).
Output ONLY python code."""


def visualizer_node(state) -> dict:
    findings = "\n".join(r["output"][:800] for r in state["results"]
                         if r["status"] == "ok")
    code = extract_code(ask(SYSTEM,
                            f"Question: {state['question']}\n\nFindings:\n{findings}"))
    run_code(code, state["run_dir"])
    charts = sorted(str(p) for p in Path(state["run_dir"]).glob("chart_*.png"))
    return {"charts": charts}
