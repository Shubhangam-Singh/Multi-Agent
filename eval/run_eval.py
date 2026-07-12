# eval/run_eval.py
# Usage:
#   python eval/run_eval.py               -> full pipeline, writes eval/results.json
#   python eval/run_eval.py --no-critic   -> critic-ablation build, writes
#                                            eval/results_no_critic.json
import json, shutil, sys, uuid, time
from pathlib import Path

# `python eval/run_eval.py` puts eval/ (not the CWD) on sys.path, which hides
# the src package. Point the import path back at the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.graph import run_pipeline
from src.llm import ask_json

JUDGE = """You are grading a data analysis answer against ground truth.
Score "correct" if the answer's core claim and key numbers (within 2% tolerance)
match the ground truth. Otherwise "incorrect".
Return JSON: {"score": "correct" | "incorrect", "reason": "<one line>"}"""


def main():
    use_critic = "--no-critic" not in sys.argv
    out_file = "eval/results.json" if use_critic else "eval/results_no_critic.json"
    print(f"Running eval {'WITH critic' if use_critic else 'WITHOUT critic (ablation)'}"
          f" -> {out_file}\n")

    questions = json.loads(Path("eval/questions.json").read_text())
    results = []

    for q in questions:
        run_dir = Path("workspace") / f"eval_{q['id']}_{uuid.uuid4().hex[:6]}"
        run_dir.mkdir(parents=True)
        local = run_dir / q["dataset"]
        shutil.copy(Path("eval/data") / q["dataset"], local)

        t0 = time.time()
        final = run_pipeline(q["question"], str(local), str(run_dir),
                             use_critic=use_critic)
        elapsed = round(time.time() - t0, 1)

        grade = ask_json(
            JUDGE,
            f"Question: {q['question']}\n"
            f"Ground truth: {q['ground_truth']}\n"
            f"System answer:\n{final['report'][:3000]}",
        )
        # code-grounded process check: did the analysis code actually use the
        # required method/filter? (LLM-judge text scoring alone can be fooled
        # by fluent reports computed the wrong way)
        method_compliance = None
        if "required_terms_in_code" in q:
            all_code = " ".join(r["code"] for r in final["results"])
            method_compliance = any(t in all_code for t in q["required_terms_in_code"])

        usage = final.get("usage") or {}
        results.append({
            **q,
            "verdict": final["verdict"],
            "retries": max(final["retry_count"] - 1, 0),
            "seconds": elapsed,
            "tokens": usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0),
            "cost_usd": round(usage.get("cost_usd", 0.0), 5),
            "score": grade["score"],
            "reason": grade["reason"],
            "method_compliance": method_compliance,
            # stored so a human can re-grade the judge's decision later
            # (eval/calibrate_judge.py) with the same context the judge saw
            "report": final["report"][:3000],
        })
        mc = "" if method_compliance is None else f", code-check: {'PASS' if method_compliance else 'FAIL'}"
        print(f"Q{q['id']}: {grade['score']} ({elapsed}s, "
              f"{results[-1]['tokens']:,} tok{mc})")

    correct = sum(r["score"] == "correct" for r in results)
    total = len(results)
    avg_s = sum(r["seconds"] for r in results) / total
    tot_cost = sum(r["cost_usd"] for r in results)
    print(f"\nAccuracy: {correct}/{total} = {correct / total:.0%}")
    checked = [r for r in results if r["method_compliance"] is not None]
    if checked:
        passed = sum(r["method_compliance"] for r in checked)
        print(f"Code-grounded method compliance: {passed}/{len(checked)}")
    print(f"Avg {avg_s:.1f}s/question · total approx ${tot_cost:.3f} at paid rates")
    Path(out_file).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
