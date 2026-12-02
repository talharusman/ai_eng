# The Wandering Kettle Knowledge Assistant: RAG, MCP and a ReAct Agent

**Name:** ________  **Roll number:** ________

Starting point: https://github.com/t-ishii66/mcp-rag-from-scratch
Environment: Google Colab (T4 GPU), ChromaDB, `intfloat/multilingual-e5-small`, MCP Python SDK, Ollama `qwen3:8b`.
AI assistance: ________ (state it as your course requires)

## 1. Architecture

```
café .txt files -> indexer -> ChromaDB
                                 ^
        MCP server: search, list_documents, get_document
                                 ^  JSON-RPC over stdio
        MCP client + application code <-> Ollama LLM
```

The LLM never touches the database. It asks for a tool, and the application runs it.

Added to the starter: chunking with metadata, a retrieval comparison, a grounded RAG step, a ReAct agent with safeguards and tests, and Colab setup.

## 2. Part A: RAG pipeline

**Load:** each `.txt` file is read. **Embed:** the E5 model turns text into a 384-number vector (`passage:` prefix for documents, `query:` for questions). **Store:** ChromaDB keeps vector, text and metadata. **Search:** the question is embedded and the nearest vectors are returned.

- **Embedding model:** puts texts with similar meaning close together.
- **Vector database:** stores the vectors and finds the nearest ones.
- **Similarity search:** ranks by cosine distance (smaller is closer). For "Do you have oat milk?" ChromaDB and my numpy calculation both gave 0.194215.
- **Top K:** the number of results returned. Too few can miss information; too many add noise.

**Semantic against keyword search:** "I want something warm to drink because it is freezing outside" returned `menu_drinks.txt`, although "warm", "freezing" and "outside" do not appear in that file.

**Improvement:** files are split at their headings into 35 sections with `source` and `section` metadata (7 entries before).

| Question | Top result before | Top result after (section, distance) | Relevant |
|---|---|---|---|
| Friday closing time | hours_access.txt (0.199) | WHEN WE ARE OPEN (0.163) | Yes |
| Can I bring my dog? | faq.txt (0.217) | ANIMALS (0.171) | Yes |
| Oat milk? | allergens.txt (0.194) | WITHOUT MILK (0.144) | Yes |
| Ham sandwich price | menu_food.txt (0.183) | SANDWICHES (0.133) | Yes |
| Parking | hours_access.txt (0.202) | PARKING AND BICYCLES (0.172) | Yes |
| Something warm | menu_drinks.txt (0.173) | TEA AND OTHER THINGS (0.173) | Yes |

**Effect:** the right file was first for 6/6 both before and after, so accuracy did not change on these questions. The average top result fell from 1401 to 394 characters, so the model receives much less unrelated text. With sections, k = 1, 3 and 5 all found the answer for 6/6.

*[Screenshot: before and after summary]*

## 3. Part B: MCP

**Initialization:** the client sends `initialize` with its protocol version, capabilities and name. The server replies with its own and the name `rag-search-server`. The client then sends `notifications/initialized`, which has no id and gets no reply.

**`tools/list`** returns each tool's name, description and argument schema. **`tools/call`** runs one tool with arguments.

**Server:** `src/server/main.py`. **Client:** `ClientSession` (`steps/03_mcp_sdk.py`). **Tools:** `search`, `list_documents`, `get_document`.

**One call traced:** client sends the request, the server runs `search`, ChromaDB finds the nearest section, and the server sends the text back with the same id.

```
-> {"jsonrpc":"2.0","id":3,"method":"tools/call",
    "params":{"name":"search","arguments":{"query":"can I bring a dog","top_k":1}}}
<- {"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text",
    "text":"[1] source: faq.txt, section: ANIMALS (distance: 0.17)\n... Dogs are welcome on the small terrace ..."}],
    "isError":false}}
```

**MCP against the tool itself:** MCP only fixes how a client finds and calls a tool. It does not search anything. The search is done by the embedding model and ChromaDB, and would work the same if called directly from Python.

*[Screenshot: raw tools/call]*

## 4. Part C: LLM and RAG

Sequence: user question -> LLM chooses a tool -> application calls it through MCP -> text is retrieved -> LLM answers from that text. If the model does not choose a tool, the application searches anyway.

| Question | Answer | Correct |
|---|---|---|
| Closing time on Friday | 22:00 | Yes |
| Cafe latte price | $4.20 | Yes |
| Can I bring my dog? | Yes, on the terrace, not inside | Yes |
| Wifi and password | kettle-guest, password on the coaster | Yes |
| Food with no dairy | Roasted vegetable sandwich, rice porridge | Yes |
| Live music on Sundays? (not in documents) | Said the information is not available | Yes |

The system prompt tells the model to use only the retrieved text and to say when information is missing. It did not invent an answer in this test.

*[Screenshot: live music answer]*

## 5. Part D: ReAct agent

A one-shot call uses one tool and then answers. The ReAct loop lets the model look at each result and choose again. **Reason:** the model's reply with a tool choice. **Act:** the application calls the MCP tool. **Observe:** the result is added to the message history.

**Safeguards:** limit of 10 iterations; checks for unknown tools and bad arguments; tool errors returned to the model; repeated calls not run again; length and time limits on model replies. For pet, food and allergy questions, a keyword rule rejects a final answer until the matching information has been looked up. If the model ignores that request once, the application does the lookup itself. Before the answer is shown, a second model call checks it against the tool results (its output is rejected if it adds lines), and a program rule removes claims that an unmentioned animal is allowed.

**Trace of the challenge request**

| Step | Decision | Arguments | Result and next decision |
|---|---|---|---|
| 1 | search | "seating" | No cat information; search food |
| 2 | search | "food" | Mostly allergy sections; read the allergen file |
| 3 | get_document | allergens.txt | All allergy notes; tried to answer |
| 4 | rejected by application | | Told to search pets |
| 5 | search | "pets and animals" | Found the ANIMALS section; tried to answer |
| 6 | rejected by application | | Told to read the food menu |
| 7 | get_document | menu_food.txt | Full menu with prices |
| 8 | draft, then check | | Unsupported pet sentence removed; confirmed and missing information listed |

A simple question (Friday closing time) used one search and then answered. With a limit of 1 step the agent stopped safely.

*[Screenshots: trace and final answer]*

## 6. Observations and limitation

- **Unsupported statement:** the draft answer said "pets are generally permitted outdoors". The documents only say that dogs are welcome on the terrace and assistance animals anywhere. Nothing is said about cats. The retrieval was correct; the model over-generalised.
- **Unreliable stopping:** in earlier runs the model answered before searching every topic, and wrongly reported information as missing. This led to the keyword rule.
- **Limit of that rule:** it only covers pet, food and allergy wording.

**What I changed:** a verification call now rewrites the draft using only the tool results, and an application rule removes any claim that an unmentioned animal is allowed and adds a fixed note. Both are unit-tested with the real bad sentence.

**Result:** in the final run the checked answer no longer contained the pet sentence. In an earlier run the checker itself added unrelated facts to a simple answer, so the program now rejects output with more lines than the draft.

**Remaining limits and next step:** the checker is the same small model and the line count cannot catch a fact changed inside a line. I would check each claim against a quoted source sentence, and have the model list the topics in a question first, in place of fixed keywords.
