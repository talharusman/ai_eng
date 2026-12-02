"""
Step 4: RAG with several questions and a guard against invented answers

    python steps/04_rag.py                      the built-in questions
    python steps/04_rag.py "your question"      one question of your own

question -> LLM picks a tool -> this script calls it over MCP
         -> retrieved text -> LLM writes the answer
"""

import asyncio
import os
import subprocess
import sys

import ollama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from client.main import mcp_tools_to_ollama_format

MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:8b")
SERVER = StdioServerParameters(command=sys.executable, args=["-m", "server.main"], env=dict(os.environ))

QUESTIONS = [
    "What time do you close on Friday?",
    "How much is a cafe latte?",
    "Can I bring my dog?",
    "Is there wifi, and how do I get the password?",
    "Which food contains no dairy?",
    "Do you have live music on Sundays?",   # not in the documents
]

GUARD = (
    "You answer questions for a cafe called The Wandering Kettle. "
    "Use only the reference text. If the reference does not contain the answer, "
    "say that the information is not available in the cafe documents and suggest "
    "asking the staff. Never guess a price, rule or menu item."
)


async def answer(session, tools, question):
    print("\n" + "=" * 72 + f"\nQUESTION: {question}")

    decision = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": "Use the search tool to look up any question about the cafe."},
            {"role": "user", "content": question},
        ],
        tools=tools,
    )
    calls = decision.message.tool_calls
    if calls:
        name, arguments = calls[0].function.name, dict(calls[0].function.arguments)
        print(f"1. LLM decision : call {name}({arguments})")
    else:
        # Do not let an answer through without evidence.
        name, arguments = "search", {"query": question}
        print("1. LLM decision : no tool call, so the application searches anyway")

    result = await session.call_tool(name, arguments)
    context = result.content[0].text if result.content else ""
    sources = [line for line in context.splitlines() if "source:" in line]
    print("2. MCP tools/call returned:")
    for line in sources[:4] or [context[:200]]:
        print(f"     {line}")

    reply = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": GUARD},
            {"role": "user", "content": f"[Reference]\n{context}\n\n[Question]\n{question}"},
        ],
        think=False,
    )
    print(f"3. ANSWER       : {reply.message.content.strip()}")


async def main():
    questions = sys.argv[1:] or QUESTIONS
    async with stdio_client(SERVER, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = mcp_tools_to_ollama_format((await session.list_tools()).tools)
            for question in questions:
                await answer(session, tools, question)


if __name__ == "__main__":
    asyncio.run(main())
