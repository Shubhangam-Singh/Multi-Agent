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

STRICT GROUNDING RULES - violating these is a serious error:
- Every number you state (percentage, mean, p-value, correlation coefficient, sample
  size, count) MUST appear literally in the Evidence text below, or be a direct,
  simple derivation of numbers that do (e.g. a difference or percentage of two
  evidence numbers). Never estimate, round to a "plausible" figure, or state a number
  you cannot point to in the evidence.
- Never name a statistical method (e.g. "logistic regression", "ANOVA", "regression
  model") or cite a p-value/test-statistic UNLESS that exact method and its output
  literally appear in the Evidence. If the evidence only shows a correlation
  coefficient, describe it as a correlation - do not upgrade it to "regression" or
  invent a p-value that was never computed.
- If the evidence is thin, weaker, or less rigorous than you'd like, say so plainly
  in Limitations. A modest, evidence-backed report is correct; a confident report
  with invented statistical detail is a serious error, worse than an honest gap.
Do not invent numbers, methods, or results not present in the evidence."""


def reporter_node(state) -> dict:
    evidence = "\n\n".join(
        f"{r['step']}:\n{r['output'][:1500]}"
        for r in state["results"] if r["status"] == "ok"
    )

    # if the critic's last verdict was rejection, the retry budget ran out with
    # a concern still open - the report must say so, not present the conclusion
    # as fully validated
    unresolved_note = ""
    if state.get("verdict") == "rejected":
        unresolved_note = (
            f"\n\nIMPORTANT: A reviewing critic's most recent feedback was NOT fully "
            f"addressed before the retry budget ran out. Outstanding concern: "
            f"{state.get('critic_feedback', '')}\n"
            f"You MUST explicitly disclose this unresolved concern in the Limitations "
            f"section, in plain language (e.g. 'A more rigorous method was recommended "
            f"but not completed'). Do not present the conclusion as fully validated."
        )

    report = ask(
        SYSTEM,
        f"Question: {state['question']}\n\n"
        f"Cleaning log: {state['cleaning_log']}\n\n"
        f"Evidence:\n{evidence}{unresolved_note}",
        max_tokens=3000,
    )
    # attach cumulative usage for this run (reporter is the terminal node)
    return {"report": report, "usage": get_usage()}
