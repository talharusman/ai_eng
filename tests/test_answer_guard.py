"""The application-level guard and verification step, tested without an LLM."""

from tests.test_react_agent import agent, call, say, Session, SCHEMAS

ANIMALS_RESULT = ("[1] source: faq.txt, section: ANIMALS (distance: 0.16)\n"
                  "Dogs are welcome on the small terrace. Assistance animals are welcome anywhere.")
EVIDENCE = [("search", {"query": "pets and animals"}, ANIMALS_RESULT)]

# The real answer line qwen3:8b produced in Colab.
BAD = ("- **Seating**: Dogs are welcome on the small terrace at the top of the stairs "
       "(FAQ, \"Animals\"). Assistance animals are allowed indoors. No explicit mention of "
       "cat seating, but pets are generally permitted outdoors.")


def test_unsupported_pet_claim_is_removed():
    answer, removed = agent.guard_animals(agent.CHALLENGE, EVIDENCE, BAD)
    assert "pets are generally permitted outdoors" in removed[0]
    assert "generally permitted" not in answer
    assert "Dogs are welcome on the small terrace" in answer
    assert "say nothing about cats" in answer


def test_negative_statements_are_kept():
    text = "The documents do not say whether cats are allowed."
    answer, removed = agent.guard_animals(agent.CHALLENGE, EVIDENCE, text)
    assert removed == [] and text in answer


def test_dog_question_is_untouched():
    text = "Dogs are welcome on the terrace."
    assert agent.guard_animals("Can I bring my dog?", EVIDENCE, text) == (text, [])


async def test_verify_step_replaces_the_draft():
    queue = iter([call("search", query="a"), say("draft with a guess")])
    answer, _ = await agent.run_agent(
        "q", Session(), [], SCHEMAS, lambda m, t: next(queue),
        verify=lambda evidence, draft: "checked answer")
    assert answer == "checked answer"


async def test_checker_that_adds_lines_is_ignored():
    queue = iter([call("search", query="a"), say("Closes at 22:00.")])
    answer, _ = await agent.run_agent(
        "q", Session(), [], SCHEMAS, lambda m, t: next(queue),
        verify=lambda evidence, draft: "Closes at 22:00.\nThe roaster was bought in 2018.")
    assert answer == "Closes at 22:00."
