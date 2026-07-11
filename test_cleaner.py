import shutil, uuid
from pathlib import Path
from src.agents.planner import summarize_schema
from src.agents.cleaner import cleaner_node

run_dir = Path("workspace") / uuid.uuid4().hex[:8]
run_dir.mkdir(parents=True)
src_file = "eval/data/superstore.csv"
local = run_dir / "superstore.csv"
shutil.copy(src_file, local)

state = {
    "file_path": str(local),
    "run_dir": str(run_dir),
    "schema_summary": summarize_schema(str(local)),
}
out = cleaner_node(state)
print("CLEANING LOG:")
for line in out["cleaning_log"]:
    print("  -", line)
print("cleaned file exists:", Path(out["cleaned_path"]).exists())
