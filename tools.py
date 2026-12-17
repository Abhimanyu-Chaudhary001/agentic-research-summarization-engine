import json
import os
import re
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS

# Search engines tried in order; single engines often block automated requests
# (DuckDuckGo's own engine returns nothing from this network).
SEARCH_BACKENDS = ["google", "yahoo", "duckduckgo", "bing", "brave"]

# Links to these hosts are ads or redirects, not result pages.
SEARCH_ENGINE_DOMAINS = ["google.com", "bing.com", "yahoo.com", "duckduckgo.com", "brave.com"]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    )
}

# Page elements that hold navigation and boilerplate rather than content.
NOISE_TAGS = ["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg"]


def parse_json(text: str):
    """Parse an LLM's JSON answer, tolerating ```json fences and text around it."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        span = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
        if span:
            return json.loads(span.group(1))
        raise


def _is_page_link(url: str) -> bool:
    """True for a real result page; False for relative, ad or search-engine redirect links."""
    if not url.startswith(("http://", "https://")):
        return False
    host = urlparse(url).netloc.lower()
    return not any(host == d or host.endswith("." + d) for d in SEARCH_ENGINE_DOMAINS)


def web_search(query: str, num_results: int = 3) -> list[dict]:
    """Return up to num_results hits as {"url", "title"}, gathered across engines.

    Engines often block or return unusable links, and which ones work changes
    between runs, so each is tried in turn until there are enough real pages.
    """
    results, seen = [], set()
    for backend in SEARCH_BACKENDS:
        try:
            # Ask for extra hits: some are dropped as ads or redirects.
            hits = DDGS(timeout=10).text(query, max_results=num_results * 2, backend=backend)
        except Exception:
            continue
        for hit in hits:
            url = hit.get("href", "")
            if _is_page_link(url) and url not in seen:
                seen.add(url)
                results.append({"url": url, "title": hit.get("title", "")})
        if len(results) >= num_results:
            break
    return results[:num_results]


WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"


def _wikipedia_headers() -> dict:
    """Wikimedia allows 10 requests/minute from anonymous clients, 200 with contact
    details in the User-Agent. Set WIKIPEDIA_CONTACT in .env (an email or URL)."""
    contact = os.getenv("WIKIPEDIA_CONTACT", "").strip()
    agent = "ResearchSummarizationEngine/1.0"
    return {"User-Agent": f"{agent} ({contact})" if contact else agent}


def key_terms(report: str, limit: int = 8) -> list[str]:
    """The report's bold terms (**...**), which name its key subjects, in order."""
    terms, seen = [], set()
    for raw in re.findall(r"\*\*(.+?)\*\*", report):
        term = re.sub(r"\s*\(.*?\)", "", raw).strip(" :.-–")  # "Swayambhunath (Monkey Temple)" -> "Swayambhunath"
        if 3 <= len(term) <= 60 and term.lower() not in seen:
            seen.add(term.lower())
            terms.append(term)
    return terms[:limit]


def _shares_word(term: str, title: str) -> bool:
    """True if the term and an article title share a word of 4+ letters."""
    words = lambda text: {w for w in re.findall(r"\w+", text.lower()) if len(w) >= 4}  # noqa: E731
    return bool(words(term) & words(title))


def question_context(question: str) -> str:
    """The question's proper nouns ("Kathmandu", "Apple"), to keep image searches on topic."""
    words = re.findall(r"[A-Za-z][\w'-]*", question)
    return " ".join(w for w in words[1:] if w[0].isupper() and w != "I")


def find_wikipedia_images(report: str, question: str = "", max_images: int = 6) -> list[dict]:
    """Find Wikipedia images of the report's key subjects.

    Each bold term is searched on Wikipedia together with the question's proper
    nouns; the top article's lead image is kept if its title shares a word with
    the term. Returns {"title", "image_url", "page_url"} dicts.
    """
    context = question_context(question)
    images, seen_titles = [], set()
    for term in key_terms(report):
        try:
            response = requests.get(
                WIKIPEDIA_API,
                params={
                    "action": "query",
                    "format": "json",
                    "generator": "search",
                    "gsrsearch": f"{term} {context}".strip(),
                    "gsrlimit": 1,
                    "prop": "pageimages|info",
                    "piprop": "thumbnail",
                    "pithumbsize": 640,
                    "inprop": "url",
                },
                headers=_wikipedia_headers(),
                timeout=10,
            )
            if response.status_code == 429:
                break  # rate limited: stop rather than keep asking; images are optional
            pages = response.json().get("query", {}).get("pages", {}).values()
        except (requests.RequestException, ValueError):
            continue
        for page in pages:
            thumbnail = page.get("thumbnail", {}).get("source")
            # Skip loose matches: a label like "Key Details" finds an unrelated article.
            if thumbnail and page["title"] not in seen_titles and _shares_word(term, page["title"]):
                seen_titles.add(page["title"])
                images.append({"title": page["title"], "image_url": thumbnail, "page_url": page["fullurl"]})
        if len(images) >= max_images:
            break
    return images


def fetch_page_text(url: str, max_chars: int = 10_000, timeout: int = 10) -> str:
    """Return the readable text of an HTML page, or "" if it can't be fetched."""
    try:
        response = requests.get(url, headers=HEADERS, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException:
        return ""
    if "html" not in response.headers.get("Content-Type", ""):
        return ""

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(NOISE_TAGS):
        tag.decompose()
    text = soup.get_text(separator="\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text).strip()
    return text[:max_chars]
