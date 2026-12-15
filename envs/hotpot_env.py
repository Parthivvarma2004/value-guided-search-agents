"""HotpotQA tools in-process, with snapshot/restore so search branches can fork the state.

Tool behaviour and output strings are the same as envs/hotpot_mcp.py (tests/test_env_parity.py).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

EnvState = Tuple[str, int]


class HotpotEnv:
    def __init__(self, context: Dict[str, List[str]]):
        self.pages: Dict[str, List[str]] = {
            str(title): [str(s) for s in sentences] for title, sentences in context.items()
        }
        self.current_title: str = ""
        self.lookup_index: int = 0

    @classmethod
    def from_row(cls, row: Dict[str, Any]) -> HotpotEnv:
        """From a row of the Hugging Face HotpotQA distractor set."""
        ctx = row.get("context", {})
        return cls(dict(zip(ctx.get("title", []), ctx.get("sentences", []))))

    def snapshot(self) -> EnvState:
        return (self.current_title, self.lookup_index)

    def restore(self, state: EnvState) -> None:
        self.current_title, self.lookup_index = state

    def search(self, entity: str) -> str:
        query = entity.strip().lower()
        matched = next((t for t in self.pages if t.lower() == query), None)
        if matched is None:
            matched = next((t for t in self.pages if query in t.lower()), None)
        if matched is not None:
            self.current_title = matched
            self.lookup_index = 0
            return f"[{matched}] " + " ".join(self.pages[matched])
        sample_titles = list(self.pages.keys())[:5]
        return f"Error: Could not find '{entity}'. Available titles: " + ", ".join(sample_titles)

    def lookup(self, keyword: str) -> str:
        if not self.current_title:
            return "Error: No article loaded. Call search(entity) first."
        sentences = self.pages.get(self.current_title, [])
        query = keyword.strip().lower()
        for idx in range(self.lookup_index, len(sentences)):
            if query in sentences[idx].lower():
                self.lookup_index = idx + 1
                return f"(Sentence {idx + 1}) {sentences[idx]}"
        return f"No more occurrences of '{keyword}' in '{self.current_title}'."

    def finish(self, answer: str) -> str:
        return f"FINAL_ANSWER: {answer}"

    def step(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        if tool_name == "search":
            return self.search(str(arguments.get("entity", "")))
        if tool_name == "lookup":
            return self.lookup(str(arguments.get("keyword", "")))
        if tool_name == "finish":
            return self.finish(str(arguments.get("answer", "")))
        # same text the MCP client returns for an unknown tool
        return f"Unknown tool: {tool_name}"
