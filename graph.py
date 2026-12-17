from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from nodes import (
    ask_user_for_more_attempts,
    evaluate_report,
    generate_search_queries,
    route_after_evaluation,
    route_to_summaries,
    search_web,
    select_assistant,
    summarize_search_result,
    write_research_report,
)
from state import ResearchState

# Classes stored in the state, which the checkpointer may restore on resume.
CHECKPOINTED_CLASSES = [
    ("state", "WebSearchResult"),
    ("state", "SearchResultSummary"),
    ("state", "ResearchReport"),
    ("state", "ReportEvaluation"),
    ("state", "ReportImage"),
]

#   START
#     -> select_assistant
#     -> generate_search_queries
#     -> search_web
#     -> summarize_search_result  (one run per search result, in parallel)
#     -> write_research_report    (waits for every summary)
#     -> evaluate_report
#     -> END if the report is more than 50% relevant,
#        else back to generate_search_queries to search again,
#        or, once max_search_attempts rounds have run,
#     -> ask_user_for_more_attempts (pauses; the user's answer resumes it)
#     -> generate_search_queries for n more rounds, or END if the user says 0
#
# The pause needs a checkpointer, so every run needs a thread id:
#   config = {"configurable": {"thread_id": "some-id"}}
#   result = graph.invoke({"user_question": "..."}, config)
#   if "__interrupt__" in result:  # paused at the attempt limit
#       result = graph.invoke(Command(resume=2), config)  # 2 more attempts


def build_graph():
    builder = StateGraph(ResearchState)

    builder.add_node("select_assistant", select_assistant)
    builder.add_node("generate_search_queries", generate_search_queries)
    builder.add_node("search_web", search_web)
    builder.add_node("summarize_search_result", summarize_search_result)
    builder.add_node("write_research_report", write_research_report)
    builder.add_node("evaluate_report", evaluate_report)
    builder.add_node(
        "ask_user_for_more_attempts",
        ask_user_for_more_attempts,
        destinations=("generate_search_queries", END),
    )

    builder.add_edge(START, "select_assistant")
    builder.add_edge("select_assistant", "generate_search_queries")
    builder.add_edge("generate_search_queries", "search_web")
    # Fan out: route_to_summaries returns one Send per search result.
    builder.add_conditional_edges(
        "search_web",
        route_to_summaries,
        ["summarize_search_result", "write_research_report"],
    )
    # Fan in: the report runs once, after all summaries are in.
    builder.add_edge("summarize_search_result", "write_research_report")
    builder.add_edge("write_research_report", "evaluate_report")
    # Loop back for new queries and a new search if the report isn't relevant enough.
    builder.add_conditional_edges(
        "evaluate_report",
        route_after_evaluation,
        ["generate_search_queries", "ask_user_for_more_attempts", END],
    )

    # The checkpointer saves the state at the pause so the run can resume.
    # It must be told it may restore our own state classes.
    serializer = JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINTED_CLASSES)
    return builder.compile(checkpointer=InMemorySaver(serde=serializer))


graph = build_graph()
