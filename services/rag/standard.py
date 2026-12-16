from data_loader import client
from rag_types import RAGResult

from .common import question_messages, retrieve


def generate_answer(question, resume_text, contexts):
    """Generate an answer from retrieved excerpts and optional resume text."""
    if not contexts and not resume_text:
        return "No matching text was found."
    instructions = "Answer the question using the provided evidence."
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=1024,
        temperature=0.1,
        # Generate the entire message to prompt the LLM.
        messages=question_messages(question, resume_text, instructions, excerpts=contexts),
    )
    return (response.choices[0].message.content or "No answer was returned.").strip()


def answer_question(question: str, top_k: int, resume_text: str | None = None) -> RAGResult:
    found = retrieve(question, top_k)
    answer = generate_answer(question, resume_text, found["contexts"])
    return {**found, "answer": answer, "num_contexts": len(found["contexts"])}
