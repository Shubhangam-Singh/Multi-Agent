# src/agents/critic.py
from src.llm import ask_json

SYSTEM = """You are a skeptical senior data scientist reviewing a junior analyst's work.
You receive: the user's question, the analysis plan, and each step's CODE and OUTPUT.
Check five things:
1. RELEVANCE - does the analysis actually answer the question asked? Check the CODE,
   not just variable names in the output - a variable named "facebook_conversions"
   is not evidence the code actually filtered to Facebook Ads. Verify any filter
   (e.g. Channel ==, Department ==) is actually present in the code when the question
   names a specific entity.
2. LOGIC - is correlation presented as causation? are confounders ignored
   (seasonality, holidays, one-off events)? is the sample too small? is a baseline missing?
3. NUMBERS - do the printed values support the implied conclusion? any contradiction
   between what the code computes and what the output claims?
4. CLEANING - did data cleaning distort the result? (e.g. missing numeric
   values filled with 0 that skew sums/averages, or rows dropped that bias the
   answer). Only reject on this if it would change the conclusion.
5. METHOD COMPLIANCE (only applies if PREVIOUS FEEDBACK is provided below) - if your
   own prior feedback named a specific method or technique (e.g. "logistic regression",
   "regression", "ANOVA", "controlling for X"), check the CODE for this retry and verify
   that exact method was actually implemented - not a different analysis that merely
   sounds similar or reaches a similarly-hedged conclusion. If the named method is absent
   from the code, REJECT again and restate the exact method required, even if the written
   conclusion sounds appropriately cautious.
Be strict but fair. Reject ONLY for flaws that would change the conclusion, and give
ONE specific, actionable fix the analyst can perform with this same dataset.
If the evidence directly answers the question with correct, consistent numbers,
APPROVE - do not reject for extra analyses the question never asked for;
minor caveats belong in the report's limitations, not in a rejection.
Return JSON: {"verdict": "approved" | "rejected", "feedback": "<specific reason and fix, or empty string>"}"""


def critic_node(state) -> dict:
    evidence = "\n\n".join(
        f"STEP: {r['step']}\nSTATUS: {r['status']}\n"
        f"CODE:\n{r.get('code', '(not captured)')[:2500]}\n\nOUTPUT:\n{r['output'][:2000]}"
        for r in state["results"]
    )

    prior_feedback = state.get("critic_feedback", "")
    prior_feedback_block = (
        f"\n\nPREVIOUS FEEDBACK YOU GAVE LAST ROUND (verify it was actually addressed "
        f"in the code above, not just paraphrased in the conclusion):\n{prior_feedback}"
        if prior_feedback else ""
    )

    cleaning_log = state.get("cleaning_log", [])
    out = ask_json(
        SYSTEM,
        f"User question: {state['question']}\n\n"
        f"Plan: {state['plan']}\n\n"
        f"Data cleaning performed:\n" + "\n".join(f"- {c}" for c in cleaning_log)
        + f"\n\nEvidence:\n{evidence}{prior_feedback_block}",
    )
    return {
        "verdict": out["verdict"],
        "critic_feedback": out.get("feedback", ""),
        "retry_count": state.get("retry_count", 0) + 1,
    }
