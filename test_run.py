import shutil, uuid
from pathlib import Path
from src.graph import run_pipeline

run_dir = Path("workspace") / uuid.uuid4().hex[:8]
run_dir.mkdir(parents=True)
local = run_dir / "superstore.csv"
shutil.copy("eval/data/superstore.csv", local)

final = run_pipeline(
    "Why did sales change over time, and which category drove it?",
    str(local), str(run_dir),
)

print("=" * 60)
print("PLAN:", final["plan"])
print("VERDICT:", final["verdict"], "| retries:", max(final["retry_count"] - 1, 0))
print("CHARTS:", final["charts"])
print("=" * 60)
print(final["report"])
