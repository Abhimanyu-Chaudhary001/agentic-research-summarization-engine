"""Streamlit interface for the research graph.

Run with:  streamlit run app.py
"""

import os
import uuid

import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

load_dotenv()
st.set_page_config(page_title="Agentic Research Summarization Engine", page_icon="🔎", layout="wide")

if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is not set. Add it to the .env file in the project folder and restart.")
    st.stop()

from graph import build_graph  # noqa: E402  (needs the key loaded first)


@st.cache_resource
def get_graph():
    """One graph per server process, so paused runs survive Streamlit reruns."""
    return build_graph()


graph = get_graph()

defaults = {"thread_id": None, "phase": "idle", "log": [], "interrupt": None, "result": None, "error": None}
for key, value in defaults.items():
    st.session_state.setdefault(key, value)


def describe(node: str, update: dict | None) -> str | None:
    """One line of progress for a node's state update."""
    update = update or {}
    if node == "select_assistant":
        return f"Chose the **{update['assistant_type']}**."
    if node == "generate_search_queries":
        queries = "; ".join(update["search_queries"])
        return f"**Search attempt {update['search_attempts']}**, queries: {queries}"
    if node == "search_web":
        return f"Found {len(update['web_search_results'])} pages."
    if node == "summarize_search_result":
        summaries = update.get("source_summaries") or []
        return f"Summarized {summaries[0].url}" if summaries else "Skipped a page that couldn't be loaded."
    if node == "write_research_report":
        return "Wrote the report." if update["final_report"].report else "No pages to write from."
    if node == "evaluate_report":
        evaluation = update["report_evaluation"]
        return f"Relevance to the question: **{evaluation.relevance_score}%**. {evaluation.feedback}"
    if node == "ask_user_for_more_attempts":
        return "Searching again." if update else "Stopped; keeping the last report."
    return None


def run_graph(graph_input) -> None:
    """Stream the graph, showing progress live, until it finishes or pauses."""
    # max_concurrency: summarize at most 2 pages at once, to stay near
    # Groq's free-tier tokens-per-minute limit.
    config = {"configurable": {"thread_id": st.session_state.thread_id}, "max_concurrency": 2}
    st.session_state.interrupt = None
    with st.status("Researching...", expanded=True) as status:
        try:
            for step in graph.stream(graph_input, config, stream_mode="updates"):
                for node, update in step.items():
                    if node == "__interrupt__":
                        st.session_state.interrupt = update[0].value
                        continue
                    line = describe(node, update)
                    if line:
                        st.session_state.log.append(line)
                        status.write(line)
        except Exception as error:  # e.g. the Gemini API rejecting the key
            st.session_state.error = f"{type(error).__name__}: {error}"
            st.session_state.phase = "error"
            return

    if st.session_state.interrupt:
        st.session_state.phase = "paused"
    else:
        st.session_state.result = graph.get_state(config).values
        st.session_state.phase = "done"


# Sidebar: search settings
with st.sidebar:
    st.header("Settings")
    num_queries = st.number_input("Search queries per attempt", 1, 10, 3)
    num_results = st.number_input("Results per query", 1, 10, 3)
    report_words = st.number_input("Report length (words)", 200, 5000, 1200, step=100)
    max_attempts = st.number_input(
        "Search attempts before asking you",
        1,
        10,
        3,
        help="If the report is 50% relevant or less after this many attempts, you're asked whether to keep searching.",
    )

st.title("Research Summarization Engine")
st.caption("Searches the web, summarizes what it finds and writes a report, retrying until it's relevant.")

with st.form("question_form"):
    question = st.text_area("Research question", placeholder="Which are the most interesting sights in Kathmandu?")
    submitted = st.form_submit_button("Research", type="primary")

if submitted:
    if not question.strip():
        st.warning("Enter a question first.")
    else:
        st.session_state.update(defaults, thread_id=str(uuid.uuid4()), log=[])
        run_graph(
            {
                "user_question": question.strip(),
                "num_search_queries": int(num_queries),
                "num_results_per_query": int(num_results),
                "report_words": f"{int(report_words):,}",
                "max_search_attempts": int(max_attempts),
            }
        )
        st.rerun()

phase = st.session_state.phase

if st.session_state.log:
    with st.expander("Research progress", expanded=phase in ("paused", "error")):
        for line in st.session_state.log:
            st.markdown(f"- {line}")

if phase == "error":
    st.error(st.session_state.error)

elif phase == "paused":
    info = st.session_state.interrupt
    st.warning(info["message"])
    st.markdown(f"**Reviewer feedback:** {info['feedback']}")
    more = st.number_input("More attempts", 1, 10, 1)
    keep_going, stop = st.columns(2)
    if keep_going.button("Keep searching", type="primary", width="stretch"):
        run_graph(Command(resume=int(more)))
        st.rerun()
    if stop.button("Stop and show the last report", width="stretch"):
        run_graph(Command(resume=0))
        st.rerun()

elif phase == "done":
    result = st.session_state.result
    report = result["final_report"]
    evaluation = result["report_evaluation"]

    score, attempts, sources = st.columns(3)
    score.metric("Relevance", f"{evaluation.relevance_score}%")
    attempts.metric("Search attempts", result["search_attempts"])
    sources.metric("Sources", len(report.sources))
    st.caption(f"Written by the {report.assistant_type}.")

    if not report.report:
        st.warning("No pages could be fetched or summarized, so there is no report. Try rephrasing the question.")
    else:
        st.download_button("Download report (.md)", report.report, file_name="research_report.md")
        if report.images:
            st.divider()
            for row_start in range(0, len(report.images), 3):
                columns = st.columns(3)
                for column, image in zip(columns, report.images[row_start : row_start + 3]):
                    column.image(image.image_url, width="stretch")
                    column.caption(f"[{image.title}]({image.page_url}) · Wikipedia")
        st.divider()
        st.markdown(report.report)
        with st.expander(f"Sources ({len(report.sources)})"):
            for url in report.sources:
                st.markdown(f"- {url}")
