import shutil, uuid
from pathlib import Path
from src.agents.planner import planner_node
from src.agents.cleaner import cleaner_node
from src.agents.analyst import analyst_node
from src.agents.visualizer import visualizer_node

run_dir = Path("workspace") / uuid.uuid4().hex[:8]
run_dir.mkdir(parents=True)
local = run_dir / "superstore.csv"
shutil.copy("eval/data/superstore.csv", local)

state = {"question": "Which region had the highest sales?",
         "file_path": str(local), "run_dir": str(run_dir)}
state.update(planner_node(state))
state.update(cleaner_node(state))
state.update(analyst_node(state))
state.update(visualizer_node(state))

print("charts generated:", state["charts"])
