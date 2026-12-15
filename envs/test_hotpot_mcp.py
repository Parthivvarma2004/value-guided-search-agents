"""Quick end-to-end check of the MCP server on two validation questions.

    python envs/test_hotpot_mcp.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import datasets
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def result_text(call_result) -> str:
    if hasattr(call_result, "content"):
        texts = [item.text for item in call_result.content if hasattr(item, "text")]
        if texts:
            return "\n".join(texts)
    return str(call_result)


async def main():
    ds = datasets.load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation[:2]")
    server = Path(__file__).parent / "hotpot_mcp.py"
    params = StdioServerParameters(command=sys.executable, args=["-u", str(server.resolve())], env=os.environ.copy())

    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools = {t.name for t in (await session.list_tools()).tools}
            assert {"load_episode", "search", "lookup", "finish"} <= tools, tools

            for row in ds:
                gold_titles = list(set(row["supporting_facts"]["title"]))
                title = gold_titles[0] if gold_titles else row["context"]["title"][0]
                context = dict(zip(row["context"]["title"], row["context"]["sentences"]))
                print(f"\nQ: {row['question']}  (gold: {row['answer']})")

                text = result_text(await session.call_tool("load_episode", {"context_json": json.dumps(context)}))
                assert f"Loaded {len(context)} articles." in text, text

                text = result_text(await session.call_tool("search", {"entity": title}))
                print(f"search({title!r}) -> {text[:120]}...")
                assert f"[{title}]" in text

                keyword = title.split()[0]
                text = result_text(await session.call_tool("lookup", {"keyword": keyword}))
                print(f"lookup({keyword!r}) -> {text}")
                assert "Sentence" in text or "No more occurrences" in text

                text = result_text(await session.call_tool("finish", {"answer": row["answer"]}))
                assert f"FINAL_ANSWER: {row['answer']}" in text

    print("\nMCP server OK")


if __name__ == "__main__":
    asyncio.run(main())
