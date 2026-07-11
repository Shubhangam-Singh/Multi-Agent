# src/agents/critic.py
from src.llm import ask_json

SYSTEM = """You are a skeptical senior data scientist reviewing a junior analyst's work.
You receive: the user's question, the analysis plan, and each step's output.
Check four things:
1. RELEVANCE - does the analysis actually answer the question asked?
2. LOGIC - is correlation presented as causation? are confounders ignored
   (seasonality, holidays, one-off events)? is the sample too small? is a baseline missing?
3. NUMBERS - do the printed values support the implied conclusion? any contradiction?
4. CLEANING - did data cleaning distort the result? (e.g. missing numeric
   values filled with 0 that skew sums/averages, or rows dropped that bias the
   answer). Only reject on this if it would change the conclusion.
Be strict but fair. Reject ONLY for flaws that would change the conclusion, and give
ONE specific, actionable fix the analyst can perform with this same dataset.
If the evidence directly answers the question with correct, consistent numbers,
APPROVE - do not reject for extra analyses the question never asked for;
minor caveats belong in the report's limitations, not in a rejection.
Return JSON: {"verdict": "approved" | "rejected", "feedback": "<specific reason and fix, or empty string>"}"""


def critic_node(state) -> dict:
    evidence = "\n\n".join(
        f"STEP: {r['step']}\nSTATUS: {r['status']}\nOUTPUT:\n{r['output'][:2000]}"
        for r in state["results"]
    )
    cleaning_log = state.get("cleaning_log", [])
    out = ask_json(
        SYSTEM,
        f"User question: {state['question']}\n\n"
        f"Plan: {state['plan']}\n\n"
        f"Data cleaning performed:\n" + "\n".join(f"- {c}" for c in cleaning_log)
        + f"\n\nEvidence:\n{evidence}",
    )
    return {
        "verdict": out["verdict"],
        "critic_feedback": out.get("feedback", ""),
        "retry_count": state.get("retry_count", 0) + 1,
    }
