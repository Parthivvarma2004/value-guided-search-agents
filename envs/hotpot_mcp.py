"""HotpotQA tools as an MCP server over stdio.

Tools: load_episode (set the 10 context paragraphs), search, lookup, finish.
Run with `python envs/hotpot_mcp.py`; agent/rollout_runner.py starts it as a subprocess.
"""

from __future__ import annotations

import json
from typing import Dict, List

from mcp.server.mcpserver import MCPServer

# The tool docstrings are the tool descriptions the model sees; agent/search/common.py
# repeats them in LLM_TOOLS. Changing them changes the prompt and the token counts.
mcp = MCPServer("HotpotQA-Env")

CONTEXT_PAGES: Dict[str, List[str]] = {}
CURRENT_PAGE_TITLE: str = ""
LOOKUP_INDEX: int = 0


@mcp.tool()
def load_episode(context_json: str) -> str:
    """Load episode context pages from a JSON string.

    Args:
        context_json: A JSON dict mapping article title to a list of sentence strings.

    Returns:
        Confirmation message with the count of loaded articles.
    """
    global CONTEXT_PAGES, CURRENT_PAGE_TITLE, LOOKUP_INDEX

    parsed = json.loads(context_json)
    CONTEXT_PAGES = {str(title): [str(s) for s in sentences] for title, sentences in parsed.items()}
    CURRENT_PAGE_TITLE = ""
    LOOKUP_INDEX = 0
    return f"Loaded {len(CONTEXT_PAGES)} articles."


@mcp.tool()
def search(entity: str) -> str:
    """Search for an article by entity/title.

    Performs a case-insensitive exact title match in CONTEXT_PAGES.
    If no exact match is found, falls back to a case-insensitive substring match.

    Args:
        entity: The entity or title name to search for.

    Returns:
        The title and concatenated text of the article if found, or an error listing available titles.
    """
    global CURRENT_PAGE_TITLE, LOOKUP_INDEX

    query = entity.strip().lower()
    matched = next((t for t in CONTEXT_PAGES if t.lower() == query), None)
    if matched is None:
        matched = next((t for t in CONTEXT_PAGES if query in t.lower()), None)

    if matched is not None:
        CURRENT_PAGE_TITLE = matched
        LOOKUP_INDEX = 0
        return f"[{matched}] " + " ".join(CONTEXT_PAGES[matched])
    sample_titles = list(CONTEXT_PAGES.keys())[:5]
    return f"Error: Could not find '{entity}'. Available titles: " + ", ".join(sample_titles)


@mcp.tool()
def lookup(keyword: str) -> str:
    """Scan the current article for the next sentence containing keyword.

    Scans starting from LOOKUP_INDEX and updates the pointer to the next sentence.

    Args:
        keyword: The keyword to search for within the current article.

    Returns:
        The matched sentence with its 1-indexed number, or a message indicating no more occurrences.
    """
    global LOOKUP_INDEX

    if not CURRENT_PAGE_TITLE:
        return "Error: No article loaded. Call search(entity) first."

    sentences = CONTEXT_PAGES.get(CURRENT_PAGE_TITLE, [])
    query = keyword.strip().lower()
    for idx in range(LOOKUP_INDEX, len(sentences)):
        if query in sentences[idx].lower():
            LOOKUP_INDEX = idx + 1
            return f"(Sentence {idx + 1}) {sentences[idx]}"
    return f"No more occurrences of '{keyword}' in '{CURRENT_PAGE_TITLE}'."


@mcp.tool()
def finish(answer: str) -> str:
    """Submit the final answer for the current episode.

    Args:
        answer: The predicted answer string.

    Returns:
        Formatted final answer string.
    """
    return f"FINAL_ANSWER: {answer}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
