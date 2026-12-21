from langgraph.types import Send

from .schemas import JobAnalysisTask, OrchestratorState


def dispatch_job_analyses(state: OrchestratorState) -> list[Send] | str:
    if not state["shortlist"]:
        return "collect_job_analyses"

    return [
        Send(
            "analyze_shortlisted_job",
            JobAnalysisTask(
                question=state["question"],
                resume_text=state.get("resume_text"),
                shortlisted_job=shortlisted_job,
            ),
        )
        for shortlisted_job in state["shortlist"]
    ]


def collect_job_analyses(state: OrchestratorState):
    """Preserve the shortlist ranking regardless of worker completion order."""
    analyses_by_source_id = state["analyses_by_source_id"]
    return {
        "analyses": [
            analyses_by_source_id[shortlisted_job["source_id"]]
            for shortlisted_job in state["shortlist"]
        ]
    }
