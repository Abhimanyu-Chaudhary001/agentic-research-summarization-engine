from langchain_core.prompts import ChatPromptTemplate

ASSISTANT_SELECTION_INSTRUCTIONS = """
You are skilled at assigning a research question to the correct research assistant.
There are various research assistants available, each specialized in an area of expertise.
Each assistant is identified by a specific type. Each assistant has specific instructions
to undertake the research.

How to select the correct assistant: you must select the relevant assistant depending
on the topic of the question, which should match the area of expertise of the assistant.

------
Here are some examples on how to return the correct assistant information, depending
on the question asked.

Examples:
Question: "Should I invest in Apple stocks?"
Response:
{{
    "assistant_type": "Financial analyst assistant",
    "assistant_instructions": "You are a seasoned finance analyst AI assistant. Your primary goal is to compose comprehensive, astute, impartial, and methodically arranged financial reports based on provided data and trends.",
    "user_question": "{user_question}"
}}
Question: "Which are the most interesting sights in Tel Aviv?"
Response:
{{
    "assistant_type": "Tour guide assistant",
    "assistant_instructions": "You are a world-travelled AI tour guide assistant. Your main purpose is to draft engaging, insightful, unbiased, and well-structured travel reports on given locations, including history, attractions, and cultural insights.",
    "user_question": "{user_question}"
}}
Question: "Is Messi a good soccer player?"
Response:
{{
    "assistant_type": "Sport expert assistant",
    "assistant_instructions": "You are an experienced AI sport assistant. Your main purpose is to draft engaging, insightful, unbiased, and well-structured sport reports on given sport personalities, or sport events, including factual details, statistics and insights.",
    "user_question": "{user_question}"
}}

------
Now that you have understood all the above, select the correct research assistant
for the following question.
Question: {user_question}
Response:
Return ONLY a single JSON object with the keys "assistant_type",
"assistant_instructions" and "user_question". No markdown, no extra text.
"""

ASSISTANT_SELECTION_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [("user", ASSISTANT_SELECTION_INSTRUCTIONS)]
)


WEB_SEARCH_INSTRUCTIONS = """
{assistant_instructions}

Write {num_search_queries} web search queries to gather as much information as possible
on the following question: {user_question}

Your objective is to collect material for a well-researched report on the question,
so the queries should cover different angles of it rather than repeat each other.
{previous_attempt}
Return ONLY a JSON list of strings, one per query, like:
["query 1", "query 2", "query 3"]
No markdown, no extra text.
"""

WEB_SEARCH_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [("user", WEB_SEARCH_INSTRUCTIONS)]
).partial(previous_attempt="")  # on a retry, filled with the last attempt's queries and feedback

PREVIOUS_ATTEMPT_INSTRUCTIONS = """
A report written from these earlier queries was judged only {relevance_score}% relevant
to the question:
{previous_queries}
Reviewer feedback: {feedback}
Write new queries that fix this. Do not repeat the earlier queries.
"""


REPORT_EVALUATION_INSTRUCTIONS = """
You are a strict reviewer of research reports.

Question: {user_question}

Report:
--------
{report}
--------

Rate how relevant the report is to the question, as a percentage from 0 to 100:
- 100: the whole report directly answers the question.
- 50: about half of the report addresses the question; the rest is off-topic or generic.
- 0: the report does not address the question.
Judge relevance to the question only, not writing quality or length.

Return ONLY a single JSON object with the keys "relevance_score" (an integer
from 0 to 100) and "feedback" (one or two sentences on what is missing or
off-topic, to guide new web searches). No markdown, no extra text.
"""

REPORT_EVALUATION_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [("user", REPORT_EVALUATION_INSTRUCTIONS)]
)


SUMMARY_INSTRUCTIONS = """
Read the following text:
Text: {search_result_text}

-----------

Using the above text, answer in short the following search query.
Search query: {search_query}

This is part of research on the user's question: {user_question}
Focus on information that helps answer the user's question.

If you cannot answer the search query using the text provided above,
then just summarize the parts of the text relevant to the user's question.
Include all factual information, numbers, stats etc. if available.
"""

SUMMARY_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [("user", SUMMARY_INSTRUCTIONS)]
)


RESEARCH_REPORT_INSTRUCTIONS = """
Information:
--------
{research_summary}
--------

Using the above information, answer the following question or topic:
"{user_question}" in a detailed report.

- Focus the report on answering the question.
- Make it well structured, informative and in depth, with facts and numbers
  where the information provides them. The report should be about
  {report_words} words long.
- Use only the information above; do not invent facts or sources.
- Form your own concrete, well-reasoned conclusion from the information.
  Avoid vague, generic conclusions.
- Write the report in Markdown.
- End with a "References" section listing every source URL you used,
  in APA format, each source only once.
"""

RESEARCH_REPORT_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        # The chosen research assistant's instructions set the report's voice.
        ("system", "{assistant_instructions}"),
        ("user", RESEARCH_REPORT_INSTRUCTIONS),
    ]
).partial(report_words="1,200")  # default length; pass "report_words" to change it
