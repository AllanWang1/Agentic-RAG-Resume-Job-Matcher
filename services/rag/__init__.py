from collections.abc import Callable

from rag_types import RAGMode, RAGResult

from . import agentic, standard

STRATEGIES: dict[RAGMode, Callable[[str, int, str | None], RAGResult]] = {
    "standard": standard.answer_question,
    "agentic": agentic.answer_question,
}
