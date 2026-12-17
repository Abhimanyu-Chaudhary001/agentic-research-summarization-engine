# Agentic Research Summarization Engine

Ask a research question and get a sourced Markdown report. The engine picks an
expert persona for the question, writes web search queries, reads and
summarizes the pages it finds, writes a report, then checks the report's
relevance to the question. If the report isn't relevant enough, it searches
again with new queries.

Built with [LangGraph](https://langchain-ai.github.io/langgraph/), LangChain,
[Groq](https://console.groq.com) (`openai/gpt-oss-120b`) and a Streamlit
interface.

## How it works

```
START
  → select_assistant          choose an expert persona (finance analyst, tour guide, …)
  → generate_search_queries   write N queries covering different angles
  → search_web                run the queries, collect result pages
  → summarize_search_result   fetch and summarize each page, in parallel
  → write_research_report     write the report from all summaries, with references
  → evaluate_report           score relevance to the question, 0–100%
      ├─ more than 50%  → END
      ├─ 50% or less    → generate_search_queries (new queries, using the reviewer's feedback)
      └─ attempt limit reached → ask_user_for_more_attempts
            ├─ n more attempts → generate_search_queries
            └─ 0               → END, keeping the last report
```

When the attempt limit is reached, the graph pauses and asks the user how
many more attempts to run. This uses a LangGraph interrupt, so every run
needs a `thread_id`.

## Setup

Requires Python 3.11 (3.10 or later should work).

```bash
conda create -n research_summarization_engine python=3.11
conda activate research_summarization_engine
pip install -r requirements.txt
```

Create a `.env` file in the project folder with a Groq API key. Keys are free
at [console.groq.com](https://console.groq.com), with no credit card.

```
GROQ_API_KEY=your_key_here
WIKIPEDIA_CONTACT=you@example.com   # optional, see below
```

Reports show Wikipedia images of the places or subjects they discuss.
Wikimedia allows only 10 API requests per minute from clients that don't
identify themselves, and 200 per minute when the User-Agent includes contact
details. Set `WIKIPEDIA_CONTACT` to an email address or URL to get the higher
limit. Without it, images may be missing when you run several reports in a row.

## Usage

### Streamlit app

```bash
streamlit run app.py --server.address localhost
```

Open http://localhost:8501. In the sidebar, set:

- **Search queries per attempt** (default 3)
- **Results per query** (default 3)
- **Report length** in words (default 1,200)
- **Search attempts before asking you** (default 3)

The page shows progress live. When the attempt limit is reached, it asks
whether to keep searching. The finished report can be downloaded as Markdown.

`--server.address localhost` keeps the app reachable only from your own
machine. Without it, Streamlit listens on all network interfaces.

### From Python

```python
from langgraph.types import Command
from graph import graph

config = {"configurable": {"thread_id": "run-1"}, "max_concurrency": 2}
result = graph.invoke(
    {
        "user_question": "Which are the most interesting sights in Kathmandu?",
        "num_search_queries": 3,      # optional, default 3
        "num_results_per_query": 3,   # optional, default 3
        "report_words": "1,200",      # optional, default "1,200"
        "max_search_attempts": 3,     # optional, default 3
    },
    config,
)

# Paused at the attempt limit: answer with how many more attempts (0 stops).
while "__interrupt__" in result:
    print(result["__interrupt__"][0].value["message"])
    result = graph.invoke(Command(resume=int(input("> "))), config)

print(result["final_report"].report)              # Markdown report
print(result["final_report"].sources)             # source URLs
print(result["final_report"].images)              # Wikipedia images
print(result["report_evaluation"].relevance_score)
```

## Project structure

| File | Contents |
|---|---|
| `app.py` | Streamlit interface |
| `graph.py` | The LangGraph graph: nodes, edges and checkpointer |
| `nodes.py` | One function per graph step, plus the routing functions |
| `state.py` | Graph state and the Pydantic data structures for each step |
| `prompts.py` | Prompt templates for each step |
| `tools.py` | Web search, page fetching and JSON parsing |
| `llm.py` | The Groq chat model |

## Configuration

- **Model:** change the default in `get_llm()` in `llm.py`. `openai/gpt-oss-20b`
  is about twice as fast and costs about half as much as the 120B default.
- **Relevance threshold:** `RELEVANCE_THRESHOLD` in `nodes.py` (default 50).
  The report must score more than this to finish.
- **Page text length:** `MAX_PAGE_CHARS` in `nodes.py` (default 6,000
  characters per page).
- **Images:** `MAX_REPORT_IMAGES` in `nodes.py` (default 6).

## Limitations

- **Free web search is unreliable.** Searches go through the `ddgs` library,
  which tries Google, Yahoo, DuckDuckGo, Bing and Brave in turn. Which engines
  answer varies from run to run, and an attempt can occasionally find no pages.
- **Some sites block automated requests.** Pages that can't be fetched are
  skipped.
- **Report length is approximate.** The model often writes more words than
  requested.
- **Paused runs live in memory.** Restarting the app or process loses them.
- **Groq's free tier has rate limits.** The free tier allows 8,000 tokens per
  minute for `openai/gpt-oss-120b`, and one report needs more than that. The
  client waits and retries when Groq says to slow down, so a report takes a few
  minutes. The Streamlit app also summarizes at most 2 pages at once. When
  calling the graph from Python, pass `"max_concurrency": 2` in the config.
