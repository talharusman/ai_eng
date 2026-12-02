"""The agent loop, tested with a scripted stand-in for the LLM."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

spec = importlib.util.spec_from_file_location(
    "agent", Path(__file__).parent.parent / "steps" / "05_react_agent.py")
agent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent)

SCHEMAS = {
    "search": {"properties": {"query": {"type": "string"}}, "required": ["query"]},
    "get_document": {"properties": {"name": {"type": "string"}}, "required": ["name"]},
}


def call(tool, /, **arguments):
    return NS(content="", tool_calls=[NS(function=NS(name=tool, arguments=arguments))])


def say(text):
    return NS(content=text, tool_calls=None)


class Session:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    async def call_tool(self, name, arguments):
        self.calls.append(arguments)
        if self.fail:
            raise RuntimeError("database down")
        return NS(content=[NS(text="result")], is_error=False)


async def run(replies, session, max_steps=6):
    queue = iter(replies)
    return await agent.run_agent("q", session, [], SCHEMAS, lambda m, t: next(queue), max_steps)


async def test_two_tools_then_answer():
    session = Session()
    answer, history = await run([call("search", query="a"), call("search", query="b"), say("done")], session)
    assert answer == "done" and len(session.calls) == 2
    assert [m["role"] for m in history].count("tool") == 2


async def test_bad_calls_are_not_executed():
    session = Session()
    _, history = await run([call("nope"), call("search"), call("search", query="a"), say("ok")], session)
    assert len(session.calls) == 1
    assert "no tool named" in history[3]["content"]


async def test_repeated_call_runs_once():
    session = Session()
    await run([call("search", query="a"), call("search", query="a"), say("ok")], session)
    assert len(session.calls) == 1


async def test_tool_exception_is_reported():
    _, history = await run([call("search", query="a"), say("ok")], Session(fail=True))
    assert "database down" in history[3]["content"]


async def test_step_limit():
    answer, _ = await run([call("search", query=str(i)) for i in range(3)], Session(), max_steps=3)
    assert answer == agent.SAFE_STOP


async def test_answer_without_evidence_is_sent_back():
    answer, _ = await run([say("guess"), call("search", query="a"), say("ok")], Session())
    assert answer == "ok"


async def test_allergy_question_requires_the_allergy_file():
    session = Session()
    queue = iter([call("search", query="food"), say("early"),
                  call("get_document", name="allergens.txt"), say("ok")])
    answer, _ = await agent.run_agent("Any allergy advice?", session, [], SCHEMAS, lambda m, t: next(queue))
    assert answer == "ok" and len(session.calls) == 2


def test_challenge_needs_pets_food_and_allergies():
    assert len(agent.missing_evidence(agent.CHALLENGE, [])) == 3
    evidence = [("search", {"query": "pets"}, "section: ANIMALS"),
                ("get_document", {"name": "menu_food.txt"}, "..."),
                ("get_document", {"name": "allergens.txt"}, "...")]
    assert agent.missing_evidence(agent.CHALLENGE, evidence) == []
    assert agent.missing_evidence("What time do you close on Friday?", []) == []


async def test_ignored_request_is_looked_up_by_the_application():
    session = Session()
    queue = iter([call("search", query="food"), say("early"), say("still early"), say("ok")])
    answer, _ = await agent.run_agent("What food is there?", session, [], SCHEMAS, lambda m, t: next(queue))
    assert answer == "ok" and session.calls[-1] == {"name": "menu_food.txt"}
