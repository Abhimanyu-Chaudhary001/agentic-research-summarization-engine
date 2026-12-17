from typing import Annotated, TypedDict

from pydantic import BaseModel, Field


class AssistantSelection(BaseModel):
    """The research assistant chosen for a question (ASSISTANT_SELECTION prompt output)."""

    assistant_type: str = Field(
        description='Kind of expert assistant, e.g. "Financial analyst assistant".'
    )
    assistant_instructions: str = Field(
        description="System instructions that set the assistant's role and the report's voice."
    )
    user_question: str = Field(description="The user's research question, unchanged.")


class WebSearchQueries(BaseModel):
    """Search queries written for a question (WEB_SEARCH prompt output)."""

    search_queries: list[str] = Field(
        description="Web search queries, each covering a different angle of the question."
    )
    user_question: str = Field(description="The user's research question, unchanged.")


class WebSearchResult(BaseModel):
    """One web page returned for one search query."""

    search_query: str = Field(description="The query that found this page.")
    user_question: str = Field(description="The user's research question, unchanged.")
    url: str = Field(description="Address of the page.")
    title: str = Field(default="", description="Page title from the search engine.")


class SearchResult(BaseModel):
    """A fetched page's text, ready to summarize (SUMMARY prompt input)."""

    url: str = Field(description="Address of the page.")
    search_query: str = Field(description="The query that found this page.")
    user_question: str = Field(description="The user's research question, unchanged.")
    search_result_text: str = Field(description="Readable text of the page, truncated.")


class SearchResultSummary(BaseModel):
    """A page's summary against its query (SUMMARY prompt output)."""

    url: str = Field(description="Address of the page, kept for the report's references.")
    search_query: str = Field(description="The query that found this page.")
    summary: str = Field(description="Facts, numbers and stats from the page relevant to the question.")


class SearchSummary(BaseModel):
    """All page summaries for a question (RESEARCH_REPORT prompt input)."""

    user_question: str = Field(description="The user's research question, unchanged.")
    assistant_instructions: str = Field(description="Sets the report's voice (system message).")
    summaries: list[SearchResultSummary] = Field(description="One summary per fetched page.")

    @property
    def research_summary(self) -> str:
        """The summaries as one text block, each with its source URL, for {research_summary}."""
        return "\n\n".join(
            f"Source URL: {s.url}\nSearch query: {s.search_query}\nSummary: {s.summary}"
            for s in self.summaries
        )


class ReportImage(BaseModel):
    """A freely licensed Wikipedia image of something the report discusses."""

    title: str = Field(description="Title of the Wikipedia article the image comes from.")
    image_url: str = Field(description="Address of the image (Wikimedia Commons).")
    page_url: str = Field(description="Address of the Wikipedia article, for attribution.")


class ResearchReport(BaseModel):
    """The finished report (RESEARCH_REPORT prompt output)."""

    user_question: str = Field(description="The user's research question, unchanged.")
    assistant_type: str = Field(description="The assistant whose voice the report is written in.")
    report: str = Field(description="The report in Markdown, ending with a References section.")
    sources: list[str] = Field(description="URLs of the pages the report was written from.")
    images: list[ReportImage] = Field(default=[], description="Images of the report's key subjects.")


class ReportEvaluation(BaseModel):
    """How relevant the report is to the question (REPORT_EVALUATION prompt output)."""

    relevance_score: int = Field(ge=0, le=100, description="Relevance to the question, 0-100 percent.")
    feedback: str = Field(description="What is missing or off-topic, to guide new searches.")


def add_or_reset(left: list | None, right: list | None) -> list:
    """Reducer: append right to left, or clear the list when right is None."""
    if right is None:
        return []
    return (left or []) + right


class SourceSummary(TypedDict):
    """One web page, summarized against the search query that found it."""

    url: str
    search_query: str
    summary: str


class ResearchState(TypedDict, total=False):
    """State shared by every node of the research graph."""

    # Input
    user_question: str
    num_search_queries: int  # how many queries to write (WEB_SEARCH prompt)
    num_results_per_query: int  # how many URLs to take per query
    report_words: str  # target report length, e.g. "1,200"

    # Set by the assistant-selection node
    assistant_type: str
    assistant_instructions: str

    # Set by the query-writing node
    search_queries: list[str]

    # Set by the web search node
    web_search_results: list[WebSearchResult]

    # Appended to by the summarize nodes, which run in parallel: the reducer
    # merges their outputs instead of overwriting. The query-writing node
    # writes None to clear the list at the start of each search attempt.
    source_summaries: Annotated[list[SearchResultSummary], add_or_reset]

    # Set by the report node
    final_report: ResearchReport

    # Set by the evaluation node; a low score sends the graph back to search again
    report_evaluation: ReportEvaluation
    search_attempts: int  # search rounds run so far, counted by the query-writing node
    max_search_attempts: int  # input: stop retrying after this many rounds (default 3)


class SummarizeInput(TypedDict):
    """Payload sent to each parallel summarize node (one per URL)."""

    url: str
    search_query: str
    user_question: str
