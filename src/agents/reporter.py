# src/agents/reporter.py
from src.llm import ask, get_usage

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
    # attach cumulative usage for this run (reporter is the terminal node)
    return {"report": report, "usage": get_usage()}
