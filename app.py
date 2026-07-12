# app.py
import time
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from src.graph import build_graph, initial_state, MAX_RETRIES
from src.llm import reset_usage
from src.state import PipelineState

# ---------------------------------------------------------------- page setup
st.set_page_config(
    page_title="InsightCrew — AI Data Science Team",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* ---------- hero ---------- */
.hero {
    background: linear-gradient(135deg, #1a2a6c 0%, #2a4d9c 55%, #00b4d8 100%);
    border-radius: 18px;
    padding: 2.2rem 2.5rem 2rem 2.5rem;
    margin-bottom: 1.2rem;
    color: white;
}
.hero h1 { margin: 0; font-size: 2.4rem; letter-spacing: -0.5px; }
.hero p  { margin: 0.4rem 0 0 0; opacity: 0.85; font-size: 1.05rem; }

/* ---------- agent cards ---------- */
.agent-card {
    border-radius: 14px;
    padding: 0.9rem 0.4rem;
    text-align: center;
    border: 1px solid rgba(128,128,128,0.25);
    background: rgba(128,128,128,0.06);
    transition: all 0.3s ease;
}
.agent-card .emoji { font-size: 1.9rem; display: block; }
.agent-card .name  { font-weight: 600; font-size: 0.85rem; margin-top: 0.25rem; }
.agent-card .role  { font-size: 0.68rem; opacity: 0.65; }
.agent-card.done {
    border-color: #2ecc71;
    background: rgba(46, 204, 113, 0.12);
    box-shadow: 0 0 12px rgba(46, 204, 113, 0.25);
}
.agent-card.active {
    border-color: #f39c12;
    background: rgba(243, 156, 18, 0.12);
    animation: pulse 1.2s infinite;
}
@keyframes pulse {
    0%   { box-shadow: 0 0 4px  rgba(243,156,18,0.3); }
    50%  { box-shadow: 0 0 16px rgba(243,156,18,0.55); }
    100% { box-shadow: 0 0 4px  rgba(243,156,18,0.3); }
}

/* ---------- verdict badges ---------- */
.badge {
    display: inline-block; padding: 0.25rem 0.9rem; border-radius: 999px;
    font-weight: 700; font-size: 0.9rem;
}
.badge.approved { background: rgba(46,204,113,0.18); color: #27ae60; border: 1px solid #27ae60; }
.badge.rejected { background: rgba(231,76,60,0.15);  color: #e74c3c; border: 1px solid #e74c3c; }

/* ---------- report card ---------- */
.report-box {
    border: 1px solid rgba(128,128,128,0.25);
    border-radius: 14px;
    padding: 1.6rem 2rem;
    background: rgba(128,128,128,0.04);
}
</style>
""", unsafe_allow_html=True)

AGENTS = [
    ("planner",    "🧭", "Planner",    "breaks down the question"),
    ("cleaner",    "🧹", "Cleaner",    "fixes messy data"),
    ("analyst",    "🔬", "Analyst",    "runs real Python"),
    ("critic",     "🧐", "Critic",     "verifies the logic"),
    ("visualizer", "📊", "Visualizer", "draws the charts"),
    ("reporter",   "📝", "Reporter",   "writes the story"),
]
AGENT_INDEX = {name: i for i, (name, *_ ) in enumerate(AGENTS)}


def friendly_error(exc: Exception) -> tuple[str, str]:
    """Map a raw pipeline exception to (title, guidance) for a clean error card."""
    msg = str(exc)
    if any(s in msg for s in ("429", "quota", "RESOURCE_EXHAUSTED", "Insufficient Balance")):
        return ("😴 The AI provider is out of quota right now",
                "All configured API keys have hit their rate/quota limit. "
                "Wait for the daily reset, add another key to `.env`, or switch "
                "`LLM_PROVIDER`. Then restart the app so it reloads `.env`.")
    if "Connection error" in msg or "APIConnectionError" in msg:
        return ("🌐 Couldn't reach the AI provider",
                "This looks like a temporary network blip between your machine and "
                "the model API. Check your internet connection and click Analyze again.")
    return ("⚠️ The analysis run hit an unexpected error",
            "Something went wrong mid-pipeline. The technical detail is below — "
            "try again, and if it persists check the terminal running Streamlit.")


def render_agent_row(placeholder, done: set, active: str | None, critic_passes: int):
    cols_html = []
    for name, emoji, label, role in AGENTS:
        cls = "agent-card"
        if name in done:
            cls += " done"
        elif name == active:
            cls += " active"
        extra = ""
        if name == "critic" and critic_passes > 1:
            extra = f"<div class='role'>pass {critic_passes}</div>"
        cols_html.append(
            f"<div class='{cls}'><span class='emoji'>{emoji}</span>"
            f"<div class='name'>{label}</div><div class='role'>{role}</div>{extra}</div>"
        )
    grid = ("<div style='display:grid;grid-template-columns:repeat(6,1fr);"
            f"gap:0.6rem'>{''.join(cols_html)}</div>")
    placeholder.markdown(grid, unsafe_allow_html=True)


# ---------------------------------------------------------------- hero
st.markdown("""
<div class="hero">
  <h1>🔍 InsightCrew</h1>
  <p>Your AI data science team — upload data, ask a question, and six agents
  plan, clean, analyze, verify, visualize, and report. With receipts.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.subheader("🤖 Meet the crew")
    for name, emoji, label, role in AGENTS:
        st.markdown(f"{emoji} **{label}** — {role}")
    st.markdown("---")
    st.subheader("💡 Try asking")
    st.markdown(
        "- Why did sales change over time?\n"
        "- Which region has the lowest sales?\n"
        "- Which category drives revenue?\n"
        "- Is there a seasonal pattern in sales?"
    )
    st.markdown("---")
    st.caption("The **Critic** agent independently reviews every analysis and can "
               f"send it back (max {MAX_RETRIES} retries) — no rubber stamps here.")

# ---------------------------------------------------------------- inputs
DEMO_PATH = Path("eval/data/superstore.csv")

col_u, col_q = st.columns([1, 1.2])
with col_u:
    file = st.file_uploader("**Upload CSV or Excel**", type=["csv", "xlsx"])
    use_demo = False
    if file is None and DEMO_PATH.exists():
        use_demo = st.toggle("✨ No file? Use the demo dataset (Superstore sales)")
with col_q:
    question = st.text_input(
        "**Ask a question about your data**",
        placeholder="Why did sales change over time?",
    )

# dataset preview
preview_df = None
if file is not None:
    try:
        preview_df = (pd.read_excel(file) if file.name.endswith(("xlsx", "xls"))
                      else pd.read_csv(file))
    except UnicodeDecodeError:
        file.seek(0)
        preview_df = pd.read_csv(file, encoding="latin1")
    file.seek(0)
elif use_demo:
    try:
        preview_df = pd.read_csv(DEMO_PATH)
    except UnicodeDecodeError:
        preview_df = pd.read_csv(DEMO_PATH, encoding="latin1")

if preview_df is not None:
    with st.expander(f"👀 Data preview — {preview_df.shape[0]:,} rows × "
                     f"{preview_df.shape[1]} columns", expanded=False):
        st.dataframe(preview_df.head(15), use_container_width=True)

run_clicked = st.button("🚀 Analyze", type="primary", use_container_width=True)

# validate on click instead of disabling the button — Streamlit only commits
# text_input on Enter/blur, so a disabled button feels broken while typing
if run_clicked:
    problems = []
    if file is None and not use_demo:
        problems.append("upload a CSV/Excel file (or switch on the demo dataset)")
    if not question.strip():
        problems.append("type a question, then press **Enter** so it registers")
    if problems:
        st.warning("Almost there — please " + " and ".join(problems) + ".")
        run_clicked = False

# ---------------------------------------------------------------- pipeline run
if run_clicked:
    run_dir = Path("workspace") / uuid.uuid4().hex[:8]
    run_dir.mkdir(parents=True)
    if file is not None:
        fpath = run_dir / file.name
        fpath.write_bytes(file.getbuffer())
    else:
        import shutil
        fpath = run_dir / DEMO_PATH.name
        shutil.copy(DEMO_PATH, fpath)

    initial: PipelineState = initial_state(question, str(fpath), str(run_dir))
    reset_usage()  # scope token/cost accounting to this run

    st.markdown("### 🎬 The crew at work")
    agent_row = st.empty()
    status_line = st.empty()

    done: set = set()
    critic_passes = 0
    final = dict(initial)
    t0 = time.time()

    render_agent_row(agent_row, done, "planner", critic_passes)
    status_line.info("🧭 Planner is reading your data's schema and drafting a plan…")
    current_label = "Planner"  # tracks who is running, for a clean error message

    graph = build_graph()
    # stream node-by-node so the user watches each agent finish
    try:
        for update in graph.stream(initial):
            for node, delta in update.items():
                final.update(delta)
                done.add(node)
                if node == "critic":
                    critic_passes += 1
                    if final["verdict"] == "rejected" and final["retry_count"] <= MAX_RETRIES:
                        # analyst is being sent back — reopen it
                        done.discard("analyst")
                        status_line.warning(
                            f"🧐 Critic rejected the analysis (pass {critic_passes}): "
                            f"“{final['critic_feedback'][:180]}…” — Analyst is redoing it."
                        )
                        render_agent_row(agent_row, done, "analyst", critic_passes)
                        current_label = "Analyst"
                        continue
                nxt_idx = AGENT_INDEX[node] + 1
                nxt = AGENTS[nxt_idx][0] if nxt_idx < len(AGENTS) else None
                render_agent_row(agent_row, done, nxt, critic_passes)
                if nxt:
                    _, emoji, label, role = AGENTS[nxt_idx]
                    status_line.info(f"{emoji} {label} is working — {role}…")
                    current_label = label
    except Exception as exc:  # pipeline failed mid-run — show a clean card, not a traceback
        status_line.empty()
        title, guidance = friendly_error(exc)
        st.error(f"### {title}\n\n{guidance}\n\n"
                 f"_Stopped while the **{current_label}** step was running._")
        with st.expander("Technical detail (for debugging)"):
            st.code(f"{type(exc).__name__}: {exc}")
        st.stop()

    elapsed = time.time() - t0
    render_agent_row(agent_row, done, None, critic_passes)
    status_line.success(f"✅ Analysis complete in {elapsed:.0f}s")
    st.balloons()

    # ------------------------------------------------------------ results
    st.markdown("---")
    retries = max(final["retry_count"] - 1, 0) if final["retry_count"] else 0
    ok_steps = sum(1 for r in final["results"] if r["status"] == "ok")

    m1, m2, m3, m4, m5 = st.columns(5)
    verdict = final["verdict"] or "n/a"
    badge_cls = "approved" if verdict == "approved" else "rejected"
    m1.markdown(f"**Critic verdict**<br><span class='badge {badge_cls}'>"
                f"{verdict.upper()}</span>", unsafe_allow_html=True)
    m2.metric("Critic retries", retries)
    m3.metric("Steps succeeded", f"{ok_steps}/{len(final['results'])}")
    m4.metric("Charts", len(final["charts"]))
    usage = final.get("usage") or {}
    tot_tokens = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
    m5.metric("Tokens (LLM calls)",
              f"{tot_tokens:,}",
              help=f"{usage.get('calls', 0)} calls · approx ${usage.get('cost_usd', 0):.4f} "
                   f"at paid rates (free on Gemini's free tier)")

    tab_report, tab_charts, tab_trace = st.tabs(
        ["📄 Report", "📊 Charts", "🔎 Agent trace"])

    with tab_report:
        with st.container(border=True):
            st.markdown(final["report"])
        st.download_button("⬇️ Download report (markdown)", final["report"],
                           file_name="insightcrew_report.md")

    with tab_charts:
        if final["charts"]:
            cols = st.columns(min(len(final["charts"]), 3))
            for i, chart in enumerate(final["charts"]):
                with cols[i % len(cols)]:
                    st.image(chart, use_container_width=True,
                             caption=Path(chart).stem.replace("_", " "))
        else:
            st.info("No charts were generated for this run — see the report's "
                    "Limitations section.")

    with tab_trace:
        st.markdown("**📋 The plan**")
        for i, step in enumerate(final["plan"], 1):
            st.markdown(f"{i}. {step}")

        st.markdown("**🧹 Cleaning log**")
        for line in final["cleaning_log"]:
            st.markdown(f"- {line}")

        if final["critic_feedback"]:
            st.markdown("**🧐 Critic's final feedback**")
            st.warning(final["critic_feedback"])

        st.markdown("**🔬 Analysis steps**")
        for r in final["results"]:
            icon = "✅" if r["status"] == "ok" else "❌"
            with st.expander(f"{icon} {r['step'][:90]}"):
                st.code(r["code"], language="python")
                st.text(r["output"][:1500])
