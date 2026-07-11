from src.agents.planner import planner_node

state = {
    "question": "Why did sales drop in a particular month?",
    "file_path": "eval/data/superstore.csv",
}
out = planner_node(state)
print("SCHEMA:\n", out["schema_summary"][:400])
print("\nPLAN:")
for i, step in enumerate(out["plan"], 1):
    print(f"  {i}. {step}")
