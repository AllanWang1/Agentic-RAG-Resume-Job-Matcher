import json

from data_loader import client
from rag_types import RAGResult

from .common import question_messages, retrieve

MAX_SEARCHES = 3

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_documents",
        "description": "Search indexed documents for excerpts relevant to a focused query.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


def answer_question(question: str, top_k: int, resume_text: str | None = None) -> RAGResult:
    instructions = (
        "Search indexed documents for relevant evidence first. "
        "If evidence is incomplete, reformulate the query or search for a missing fact. "
        "Use focused search terms and omit personal identifiers."
    )
    messages = question_messages(question, resume_text, instructions)
    contexts = {}
    sources = {}
    searches = {}

    for search_round in range(MAX_SEARCHES):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.1,
            max_tokens=1024,
            messages=messages,
            tools=[SEARCH_TOOL],
            tool_choice="required" if search_round == 0 else "auto",
            parallel_tool_calls=False,
        )
        message = response.choices[0].message
        if not message.tool_calls:
            break

        # Send the tool request back alongside its matching tool response.
        messages.append(message.model_dump(include={"role", "content", "tool_calls"}, exclude_none=True))
        for call in message.tool_calls:
            result = {"error": "Use search_documents with a nonempty text query."}
            if call.type == "function" and call.function.name == "search_documents":
                try:
                    arguments = json.loads(call.function.arguments)
                except json.JSONDecodeError:
                    arguments = {}
                query = arguments.get("query") if isinstance(arguments, dict) else None
                if isinstance(query, str) and 0 < len(query.strip()) <= 10000:
                    query = query.strip()
                    if query not in searches and len(searches) < MAX_SEARCHES:
                        searches[query] = retrieve(query, top_k)
                    if query in searches:
                        result = searches[query]
                        contexts.update(dict.fromkeys(result["contexts"]))
                        sources.update(dict.fromkeys(result["sources"]))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
    else:
        # Finish with the evidence already collected once the search budget is exhausted.
        message = None
        if contexts or resume_text:
            response = client.chat.completions.create(
                model="gpt-4o-mini", temperature=0.1, max_tokens=1024, messages=messages
            )
            message = response.choices[0].message

    answer = "No matching text was found."
    if contexts or resume_text:
        answer = (message.content or "No answer was returned.").strip()

    return {
        "answer": answer,
        "contexts": list(contexts),
        "sources": list(sources),
        "num_contexts": len(contexts),
        "search_queries": list(searches),
    }
