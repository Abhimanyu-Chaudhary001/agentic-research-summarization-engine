from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import END
from langgraph.types import Command, Send, interrupt

from llm import get_llm
from prompts import (
    ASSISTANT_SELECTION_PROMPT_TEMPLATE,
    PREVIOUS_ATTEMPT_INSTRUCTIONS,
    REPORT_EVALUATION_PROMPT_TEMPLATE,
    RESEARCH_REPORT_PROMPT_TEMPLATE,
    SUMMARY_PROMPT_TEMPLATE,
    WEB_SEARCH_PROMPT_TEMPLATE,
)
from state import (
    AssistantSelection,
    ReportEvaluation,
    ReportImage,
    ResearchReport,
    ResearchState,
    SearchResult,
    SearchResultSummary,
    SearchSummary,
    WebSearchQueries,
    WebSearchResult,
)
from tools import fetch_page_text, find_wikipedia_images, parse_json, web_search

DEFAULT_NUM_SEARCH_QUERIES = 3
DEFAULT_NUM_RESULTS_PER_QUERY = 3
MAX_PAGE_CHARS = 6_000  # per page; kept small for Groq's tokens-per-minute limit
MAX_REPORT_IMAGES = 6
RELEVANCE_THRESHOLD = 50  # the report must score more than this (percent) to finish
DEFAULT_MAX_SEARCH_ATTEMPTS = 3  # rounds before asking the user whether to keep searching

llm = get_llm()
to_text = StrOutputParser()


def select_assistant(state: ResearchState) -> dict:
    """Choose the research assistant whose expertise fits the question."""
    answer = (ASSISTANT_SELECTION_PROMPT_TEMPLATE | llm | to_text).invoke(
        {"user_question": state["user_question"]}
    )
    selection = AssistantSelection.model_validate(
        {**parse_json(answer), "user_question": state["user_question"]}  # keep the user's wording
    )
    return {
        "assistant_type": selection.assistant_type,
        "assistant_instructions": selection.assistant_instructions,
    }


def generate_search_queries(state: ResearchState) -> dict:
    """Write web search queries covering different angles of the question.

    On a retry, the previous queries and the evaluator's feedback go into the
    prompt so the new queries differ, and the old summaries are cleared.
    """
    num_queries = state.get("num_search_queries", DEFAULT_NUM_SEARCH_QUERIES)
    inputs = {
        "assistant_instructions": state["assistant_instructions"],
        "num_search_queries": num_queries,
        "user_question": state["user_question"],
    }
    evaluation = state.get("report_evaluation")
    if evaluation:
        inputs["previous_attempt"] = PREVIOUS_ATTEMPT_INSTRUCTIONS.format(
            relevance_score=evaluation.relevance_score,
            previous_queries="\n".join(f"- {q}" for q in state.get("search_queries", [])),
            feedback=evaluation.feedback,
        )
    answer = (WEB_SEARCH_PROMPT_TEMPLATE | llm | to_text).invoke(inputs)
    # The prompt returns a bare JSON list; wrap it in the model to validate it.
    queries = WebSearchQueries(search_queries=parse_json(answer), user_question=state["user_question"])
    return {
        "search_queries": queries.search_queries[:num_queries],
        "search_attempts": state.get("search_attempts", 0) + 1,
        "source_summaries": None,  # start this attempt with no summaries
    }


def search_web(state: ResearchState) -> dict:
    """Run every query and collect the result pages, skipping duplicate URLs."""
    num_results = state.get("num_results_per_query", DEFAULT_NUM_RESULTS_PER_QUERY)
    seen, results = set(), []
    for query in state["search_queries"]:
        for hit in web_search(query, num_results):
            if hit["url"] not in seen:
                seen.add(hit["url"])
                results.append(
                    WebSearchResult(
                        search_query=query,
                        user_question=state["user_question"],
                        url=hit["url"],
                        title=hit["title"],
                    )
                )
    return {"web_search_results": results}


def route_to_summaries(state: ResearchState) -> list[Send] | str:
    """Send each search result to its own summarize_search_result run, in parallel.

    With no results, go straight to the report node, which reports the failure.
    """
    results = state.get("web_search_results", [])
    if not results:
        return "write_research_report"
    return [Send("summarize_search_result", result) for result in results]


def summarize_search_result(result: WebSearchResult) -> dict:
    """Fetch one page and summarize it against its query; skip it if it fails."""
    text = fetch_page_text(result.url, MAX_PAGE_CHARS)
    if not text:
        return {"source_summaries": []}

    page = SearchResult(
        url=result.url,
        search_query=result.search_query,
        user_question=result.user_question,
        search_result_text=text,
    )
    try:
        summary = (SUMMARY_PROMPT_TEMPLATE | llm | to_text).invoke(page.model_dump(exclude={"url"}))
    except Exception:
        return {"source_summaries": []}
    return {
        "source_summaries": [
            SearchResultSummary(url=page.url, search_query=page.search_query, summary=summary)
        ]
    }


def write_research_report(state: ResearchState) -> dict:
    """Write the final report from all page summaries, in the assistant's voice."""
    research = SearchSummary(
        user_question=state["user_question"],
        assistant_instructions=state["assistant_instructions"],
        summaries=state.get("source_summaries", []),
    )
    if not research.summaries:
        # Nothing to write from: leave the report empty so the evaluator retries.
        return {
            "final_report": ResearchReport(
                user_question=research.user_question,
                assistant_type=state.get("assistant_type", ""),
                report="",
                sources=[],
            )
        }

    prompt = RESEARCH_REPORT_PROMPT_TEMPLATE
    if state.get("report_words"):
        prompt = prompt.partial(report_words=state["report_words"])
    report = (prompt | llm | to_text).invoke(
        {
            "assistant_instructions": research.assistant_instructions,
            "research_summary": research.research_summary,
            "user_question": research.user_question,
        }
    )
    return {
        "final_report": ResearchReport(
            user_question=research.user_question,
            assistant_type=state.get("assistant_type", ""),
            report=report,
            sources=[s.url for s in research.summaries],
            images=[ReportImage(**image) for image in find_wikipedia_images(report, research.user_question, MAX_REPORT_IMAGES)],
        )
    }


def evaluate_report(state: ResearchState) -> dict:
    """Score how relevant the report is to the question, from 0 to 100 percent."""
    report = state["final_report"].report
    if not report.strip():
        evaluation = ReportEvaluation(
            relevance_score=0,
            feedback="No pages could be fetched or summarized, so no report was written. "
            "Try broader or differently worded queries.",
        )
    else:
        answer = (REPORT_EVALUATION_PROMPT_TEMPLATE | llm | to_text).invoke(
            {"user_question": state["user_question"], "report": report}
        )
        evaluation = ReportEvaluation.model_validate(parse_json(answer))
    return {"report_evaluation": evaluation}


def route_after_evaluation(state: ResearchState) -> str:
    """Finish if the report is more than 50% relevant; otherwise search again.

    Once max_search_attempts rounds have run, ask the user instead of looping on.
    """
    if state["report_evaluation"].relevance_score > RELEVANCE_THRESHOLD:
        return END
    if state.get("search_attempts", 0) >= state.get("max_search_attempts", DEFAULT_MAX_SEARCH_ATTEMPTS):
        return "ask_user_for_more_attempts"
    return "generate_search_queries"


def ask_user_for_more_attempts(state: ResearchState) -> Command:
    """Pause the graph and ask the user how many more search rounds to run.

    Resume with Command(resume=n): n > 0 searches n more times, 0 stops and
    keeps the last report. The graph must be compiled with a checkpointer.
    """
    evaluation = state["report_evaluation"]
    answer = interrupt(
        {
            "message": (
                f"After {state['search_attempts']} search attempts the report is only "
                f"{evaluation.relevance_score}% relevant. How many more attempts? (0 to stop)"
            ),
            "search_attempts": state["search_attempts"],
            "relevance_score": evaluation.relevance_score,
            "feedback": evaluation.feedback,
        }
    )
    try:
        more = int(answer)
    except (TypeError, ValueError):
        raise ValueError(f"Expected a whole number of extra attempts, got {answer!r}.") from None
    if more < 0:
        raise ValueError(f"Extra attempts can't be negative, got {more}.")
    if more == 0:
        return Command(goto=END)
    return Command(
        update={"max_search_attempts": state["search_attempts"] + more},
        goto="generate_search_queries",
    )
