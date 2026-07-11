# eval/calibrate_judge.py
# Experiment 2 (judge calibration): a human re-grades every LLM-judge decision
# and we report the agreement rate. Run AFTER an eval:
#   python eval/calibrate_judge.py                 -> grades eval/results.json
#   python eval/calibrate_judge.py --no-critic     -> grades eval/results_no_critic.json
#
# For each question you see exactly what the judge saw (question, ground truth,
# the system's report) plus the judge's verdict. Answer whether YOU would give
# the same verdict. Agreement % goes into the README metrics table.
import json
import random
import sys
from pathlib import Path

# same bootstrap as run_eval.py: make the command runnable from the project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    src = ("eval/results_no_critic.json" if "--no-critic" in sys.argv
           else "eval/results.json")
    path = Path(src)
    if not path.exists():
        print(f"{src} not found - run the eval first (python eval/run_eval.py)")
        return

    results = json.loads(path.read_text())
    random.shuffle(results)  # avoid grading in question order

    agreements = []
    for i, r in enumerate(results, 1):
        print("=" * 70)
        print(f"[{i}/{len(results)}] Q{r['id']}: {r['question']}")
        print(f"\nGROUND TRUTH: {r['ground_truth']}")
        report = r.get("report", "")
        if report:
            print(f"\nSYSTEM ANSWER (what the judge graded):\n{report[:1500]}")
        else:
            print("\n(no stored report - re-run the eval to capture reports; "
                  "grading on the judge's reason alone)")
        print(f"\nJUDGE SAID: {r['score'].upper()} - {r['reason']}")

        while True:
            ans = input("\nDo you AGREE with the judge? [y]es / [n]o / [s]kip: ").strip().lower()
            if ans in ("y", "n", "s"):
                break
        if ans == "s":
            continue
        agreements.append(ans == "y")

    if not agreements:
        print("\nNothing graded.")
        return

    agree = sum(agreements)
    total = len(agreements)
    print("\n" + "=" * 70)
    print(f"Human/judge agreement: {agree}/{total} = {agree / total:.0%}")
    out = {"source": src, "graded": total, "agreed": agree,
           "agreement_pct": round(100 * agree / total, 1)}
    Path("eval/judge_calibration.json").write_text(json.dumps(out, indent=2))
    print("Saved to eval/judge_calibration.json - put the % in the README table.")


if __name__ == "__main__":
    main()
