from langgraph.graph import END, START, StateGraph

from .agents.analyzer import analyzer_agent
from .agents.shortlist import shortlist_agent
from .dispatcher import collect_job_analyses, dispatch_job_analyses
from .schemas import AnalysisResult, OrchestratorState, ShortlistRequest

MAX_CONCURRENT_JOB_ANALYSES = 5

builder = StateGraph(OrchestratorState, input_schema=ShortlistRequest, output_schema=AnalysisResult)
builder.add_node("shortlist_agent", shortlist_agent)
builder.add_node("analyzer_agent", analyzer_agent)
builder.add_node("collect_job_analyses", collect_job_analyses)
builder.add_edge(START, "shortlist_agent")
builder.add_conditional_edges(
    "shortlist_agent", dispatch_job_analyses, ["analyzer_agent", "collect_job_analyses"]
)
builder.add_edge("analyzer_agent", "collect_job_analyses")
builder.add_edge("collect_job_analyses", END)
orchestrator = builder.compile(name="job_analysis").with_config(
    max_concurrency=MAX_CONCURRENT_JOB_ANALYSES
)
