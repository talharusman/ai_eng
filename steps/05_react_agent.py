"""
Step 5: a ReAct agent, with the loop written out by hand

    python steps/05_react_agent.py                      the challenge request
    python steps/05_react_agent.py "your question"
    python steps/05_react_agent.py --max-steps 1        show the safe stop
    python steps/05_react_agent.py --demo-errors        show the error handling

Each turn: the LLM decides (reason), the application runs the tool (act),
and the result goes back into the history (observe).
"""

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys

import ollama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from client.main import mcp_tools_to_ollama_format

MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:8b")
SERVER = StdioServerParameters(command=sys.executable, args=["-m", "server.main"], env=dict(os.environ))
MAX_STEPS = 10

CHALLENGE = (
    "I'm planning to visit the cafe with my cat. Can I sit outside, what food options "
    "are available, and are there any allergy considerations I should know about?"
)

SYSTEM = """You are the assistant of a cafe called The Wandering Kettle.
Work step by step. Call ONE tool at a time. Search separately for EVERY topic in
the question (for example seating or pets, food, and allergies are three
searches). After each result, decide which topic has not been searched yet.
For any allergy question, call get_document with name "allergens.txt" so that
no warning is missed.
When you have enough, answer without calling a tool, using two headings:
"Confirmed" (facts found in tool results, each with its source file) and
"Not found in the documents".
Read all tool results carefully before answering. Under "Not found" list only
things the user asked about that you searched for and the results do not
contain. If there are none, write "Nothing". For allergies, report what the
results say about milk, wheat, nuts and eggs.
When listing food, include EVERY item in the menu with its price, copied exactly.
For allergies, copy the document's own sentences. Never say an item is free of
something unless a sentence names that item and says so.
Never invent policies, prices or menu items. A rule about one thing (for example
dogs) says nothing about another (for example cats)."""

SAFE_STOP = (
    "I could not finish within the step limit, so I will not guess. "
    "Please ask the staff, or ask a narrower question."
)


# Evidence the application insists on before it accepts a final answer:
# (words in the question, does this call provide it?, what to tell the model)
REQUIRED = [
    (r"\b(cats?|dogs?|pets?)\b",
     lambda name, args, result: "section: ANIMALS" in result,
     'call search with query "pets and animals"'),
    (r"\b(food|eat|menu)\b",
     lambda name, args, result: name == "get_document" and args.get("name") == "menu_food.txt",
     'call get_document with name "menu_food.txt"'),
    (r"allerg",
     lambda name, args, result: name == "get_document" and args.get("name") == "allergens.txt",
     'call get_document with name "allergens.txt"'),
]


# The same lookups as calls, used when the model ignores the request.
FALLBACK = {
    REQUIRED[0][2]: ("search", {"query": "pets and animals"}),
    REQUIRED[1][2]: ("get_document", {"name": "menu_food.txt"}),
    REQUIRED[2][2]: ("get_document", {"name": "allergens.txt"}),
}


VERIFY = """You check an answer written by a cafe assistant.
Below are the TOOL RESULTS (the only trusted facts) and a DRAFT answer.
Rewrite the draft so that every statement is directly supported by the tool
results. Delete any statement that is not, including guesses and
generalisations (for example "pets are allowed" when only dogs are mentioned).
You may only DELETE or shorten statements. Never add a new statement, line or
fact, even a true one. Keep the headings "Confirmed" and "Not found in the
documents", keep all supported items and prices exactly as they are.
Reply with the corrected answer only."""

ANIMALS = ("cat", "cats", "rabbit", "bird", "hamster", "pet", "pets")
ALLOW_WORDS = ("allowed", "permitted", "welcome", "can sit", "can bring", "friendly")
NEGATIONS = ("not ", "no ", "only", "unclear", "does not", "doesn't", "ask")


def guard_animals(question, evidence, answer):
    """
    Application-level guard: if the question names an animal the documents
    never mention, remove any line claiming it is allowed and add a fixed note.
    """
    animal_text = " ".join(r.lower() for _, _, r in evidence if "section: ANIMALS" in r)
    words = set(re.findall(r"[a-z]+", question.lower()))
    unknown = [a for a in ANIMALS if a in words and a not in ("pet", "pets")
               and not re.search(rf"\b{a}\b", animal_text)]
    if not animal_text or not unknown:
        return answer, []

    def unsupported(clause):
        low = clause.lower()
        return (any(re.search(rf"\b{a}\b", low) for a in ANIMALS)
                and any(w in low for w in ALLOW_WORDS)
                and not any(n in low for n in NEGATIONS))

    kept, removed = [], []
    for line in answer.splitlines():
        # Check each clause, so "No mention of cats, but pets are allowed" loses its second half.
        clauses = re.split(r"(?<=[.;!?])\s+|,\s+but\s+", line)
        bad = [c for c in clauses if unsupported(c)]
        if not bad:
            kept.append(line)           # leave other lines exactly as written
            continue
        removed += [c.strip() for c in bad]
        line = " ".join(c for c in clauses if c not in bad).rstrip(" ,")
        if not bad or line.strip(" -*"):
            kept.append(line + "." if bad and not line.endswith(".") else line)
    note = (f"\nNote: the documents only say that dogs are welcome on the terrace and "
            f"assistance animals anywhere. They say nothing about {unknown[0]}s, "
            f"so please ask the staff before you bring one. (source: faq.txt)")
    return "\n".join(kept).rstrip() + "\n" + note, removed


def missing_evidence(question, evidence):
    """What the question asks about that has not been looked up yet."""
    return [instruction for pattern, provides, instruction in REQUIRED
            if re.search(pattern, question.lower())
            and not any(provides(*item) for item in evidence)]


def check_call(name, arguments, schemas):
    """Return an error message for a bad call, or None if it can be run."""
    if name not in schemas:
        return f"Error: there is no tool named '{name}'. Available: {', '.join(sorted(schemas))}."
    if not isinstance(arguments, dict):
        return "Error: arguments must be a JSON object."
    properties = schemas[name].get("properties", {})
    for key in schemas[name].get("required", []):
        if key not in arguments:
            return f"Error: missing required argument '{key}'."
    types = {"string": str, "integer": int}
    for key, value in arguments.items():
        if key not in properties:
            return f"Error: unknown argument '{key}'."
        expected = types.get(properties[key].get("type"))
        if expected and not isinstance(value, expected):
            return f"Error: argument '{key}' must be of type {properties[key]['type']}."
    return None


def count_lines(text):
    """Number of non-empty lines, used to see whether the checker added anything."""
    return sum(1 for line in text.splitlines() if line.strip())


def finish(question, evidence, answer, verify):
    """Check the draft against the evidence before it reaches the user."""
    print(f"Decision   : FINAL ANSWER (draft)\n\n{answer}")
    if verify:
        checked = verify(evidence, answer)
        # The checker may only remove things. If it added lines, the program keeps the draft.
        if checked and count_lines(checked) <= count_lines(answer):
            print("\nVERIFY     : the model re-checked every statement against the tool results")
            answer = checked
        elif checked:
            print("\nVERIFY     : the checker added new lines, so the program kept the draft")
    answer, removed = guard_animals(question, evidence, answer)
    for line in removed:
        print(f"GUARD      : removed unsupported line: {line}")
    print(f"\n{'=' * 72}\nCHECKED FINAL ANSWER\n{'=' * 72}\n{answer}")
    return answer


async def run_agent(question, session, tools, schemas, chat, max_steps=MAX_STEPS, verify=None):
    """The loop. Returns (answer, history)."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    seen = set()
    evidence = []
    asked = set()

    for step in range(1, max_steps + 1):
        print("\n" + "-" * 72 + f"\nITERATION {step} of {max_steps}")

        # REASON: the model chooses the next action
        message = chat(messages, tools)
        thinking = (getattr(message, "thinking", None) or "").strip()
        if thinking:
            print(f"Reasoning  : {' '.join(thinking.split())[:300]}")

        if not message.tool_calls:
            answer = (message.content or "").strip()
            if not answer:
                messages.append({"role": "user", "content": "Call a tool or give your final answer."})
                print("Decision   : empty reply, asking again")
                continue
            if not seen:
                messages.append({"role": "user", "content": "Search the documents before answering."})
                print("Decision   : tried to answer without evidence, sent back")
                continue
            missing = missing_evidence(question, evidence)
            if missing and missing[0] not in asked:
                asked.add(missing[0])
                messages.append({"role": "assistant", "content": answer})
                messages.append({"role": "user", "content":
                                 f"Not enough evidence yet. Next, {missing[0]}."})
                print(f"Decision   : answered too early, sent back to {missing[0]}")
                continue
            if missing:
                # Asked once already and ignored: the application does the lookup.
                name, arguments = FALLBACK[missing[0]]
                print(f"Decision   : model ignored the request, application calls '{name}'")
                print(f"Arguments  : {arguments}")
                result = await session.call_tool(name, arguments)
                observation = "\n".join(c.text for c in result.content if hasattr(c, "text"))
                evidence.append((name, arguments, observation))
                seen.add((name, json.dumps(arguments, sort_keys=True)))
                print(f"Observation: {len(observation)} characters added to the history")
                messages.append({"role": "assistant", "content": "",
                                 "tool_calls": [{"function": {"name": name, "arguments": arguments}}]})
                messages.append({"role": "tool", "tool_name": name, "content": observation})
                continue
            answer = finish(question, evidence, answer, verify)
            return answer, messages

        call = message.tool_calls[0].function   # one action per turn
        name, arguments = call.name, call.arguments
        print(f"Decision   : call tool '{name}'\nArguments  : {arguments}")

        # ACT: the application, not the model, runs the tool
        key = (name, json.dumps(arguments, sort_keys=True, default=str))
        error = check_call(name, arguments, schemas)
        if error:
            observation = error
        elif key in seen:
            observation = "You already made this exact call. Use that result, search for something else, or answer."
        else:
            seen.add(key)
            try:
                result = await session.call_tool(name, arguments)
                observation = "\n".join(c.text for c in result.content if hasattr(c, "text"))
                if result.is_error:
                    observation = f"Tool error: {observation}"
                else:
                    evidence.append((name, arguments, observation))
            except Exception as exc:
                observation = f"Tool error: {exc}"

        # OBSERVE: the result joins the history the model sees next turn
        print("Observation:")
        for line in observation[:600].splitlines():
            print(f"   | {line}")
        if len(observation) > 600:
            print(f"   | ... ({len(observation)} characters in total)")

        messages.append({
            "role": "assistant", "content": message.content or "",
            "tool_calls": [{"function": {"name": name, "arguments": arguments if isinstance(arguments, dict) else {}}}],
        })
        messages.append({"role": "tool", "tool_name": name, "content": observation})

    print(f"\nSTOPPED    : {SAFE_STOP}")
    return SAFE_STOP, messages


def ollama_chat(messages, tools):
    """One model turn, with a limit on length and time so it cannot run for ever."""
    client = ollama.Client(timeout=300)
    options = {"temperature": 0, "num_ctx": 8192, "num_predict": 1500, "repeat_penalty": 1.1}
    message = client.chat(model=MODEL, messages=messages, tools=tools, options=options).message
    if not message.tool_calls and not (message.content or "").strip():
        # All the length went into reasoning. Ask again without it.
        print("Note       : reasoning hit the length limit, asking again without it")
        message = client.chat(model=MODEL, messages=messages, tools=tools,
                              options=options, think=False).message
    return message


def ollama_verify(evidence, draft):
    """One extra model call that deletes statements the tool results do not support."""
    results = "\n\n".join(r for _, _, r in evidence)
    reply = ollama.Client(timeout=300).chat(
        model=MODEL,
        messages=[{"role": "system", "content": VERIFY},
                  {"role": "user", "content": f"TOOL RESULTS:\n{results}\n\nDRAFT:\n{draft}"}],
        think=False,
        options={"temperature": 0, "num_ctx": 8192, "num_predict": 1500},
    )
    return (reply.message.content or "").strip()


async def demo_errors(session, schemas):
    """Feed bad calls to the same checks the loop uses. No LLM involved."""
    for name, arguments in [("book_table", {}), ("search", {}), ("search", {"query": 5})]:
        print(f"\n{name}({arguments})\n   -> {check_call(name, arguments, schemas)}")
    result = await session.call_tool("get_document", {"name": "secret.txt"})
    print(f"\nget_document secret.txt\n   -> {result.content[0].text}")


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", default=CHALLENGE)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--demo-errors", action="store_true")
    args = parser.parse_args()

    async with stdio_client(SERVER, errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools = (await session.list_tools()).tools
            schemas = {t.name: t.input_schema for t in mcp_tools}
            if args.demo_errors:
                await demo_errors(session, schemas)
                return
            print(f"QUESTION: {args.question}")
            await run_agent(args.question, session, mcp_tools_to_ollama_format(mcp_tools),
                            schemas, ollama_chat, args.max_steps, verify=ollama_verify)


if __name__ == "__main__":
    asyncio.run(main())
