# src/graph.py
from langgraph.graph import StateGraph, START, END
from src.state import PipelineState
from src.llm import reset_usage
from src.agents.planner import planner_node
from src.agents.cleaner import cleaner_node
from src.agents.analyst import analyst_node
from src.agents.critic import critic_node
from src.agents.visualizer import visualizer_node
from src.agents.reporter import reporter_node

MAX_RETRIES = 2


def route_after_critic(state: PipelineState) -> str:
    """The graph — not any agent — decides whether to retry."""
    if state["verdict"] == "rejected" and state["retry_count"] <= MAX_RETRIES:
        return "analyst"        # send back with feedback
    return "visualizer"          # approved, or retry budget exhausted


def build_graph():
    g = StateGraph(PipelineState)
    g.add_node("planner", planner_node)
    g.add_node("cleaner", cleaner_node)
    g.add_node("analyst", analyst_node)
    g.add_node("critic", critic_node)
    g.add_node("visualizer", visualizer_node)
    g.add_node("reporter", reporter_node)

    g.add_edge(START, "planner")
    g.add_edge("planner", "cleaner")
    g.add_edge("cleaner", "analyst")
    g.add_edge("analyst", "critic")
    g.add_conditional_edges(
        "critic", route_after_critic,
        {"analyst": "analyst", "visualizer": "visualizer"},
    )
    g.add_edge("visualizer", "reporter")
    g.add_edge("reporter", END)
    return g.compile()


def build_graph_no_critic():
    """Ablation build for the Phase 6 experiment: identical pipeline with the
    critic bypassed entirely. The accuracy delta vs build_graph() measures the
    critic's contribution."""
    g = StateGraph(PipelineState)
    g.add_node("planner", planner_node)
    g.add_node("cleaner", cleaner_node)
    g.add_node("analyst", analyst_node)
    g.add_node("visualizer", visualizer_node)
    g.add_node("reporter", reporter_node)
    g.add_edge(START, "planner")
    g.add_edge("planner", "cleaner")
    g.add_edge("cleaner", "analyst")
    g.add_edge("analyst", "visualizer")   # skip critic entirely
    g.add_edge("visualizer", "reporter")
    g.add_edge("reporter", END)
    return g.compile()


def initial_state(question: str, file_path: str, run_dir: str) -> PipelineState:
    """The zeroed whiteboard for one run. Single source of truth so app.py and
    run_pipeline can't drift out of sync on the schema."""
    return {
        "question": question, "file_path": file_path, "run_dir": run_dir,
        "schema_summary": "", "plan": [], "cleaned_path": "",
        "cleaning_log": [], "results": [], "verdict": "",
        "critic_feedback": "", "retry_count": 0, "charts": [], "report": "",
        "usage": {},
    }


def run_pipeline(question: str, file_path: str, run_dir: str,
                 use_critic: bool = True) -> PipelineState:
    reset_usage()  # scope token/cost accounting to this run
    graph = build_graph() if use_critic else build_graph_no_critic()
    return graph.invoke(initial_state(question, file_path, run_dir))
