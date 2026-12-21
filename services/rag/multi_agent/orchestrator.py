from langgraph.graph import END, START, StateGraph

from .agents.analyzer import analyzer_agent
from .agents.shortlist import shortlist_agent
from .schemas import AnalysisResult, OrchestratorState, ShortlistRequest

builder = StateGraph(OrchestratorState, input_schema=ShortlistRequest, output_schema=AnalysisResult)
builder.add_node("shortlist_agent", shortlist_agent)
builder.add_node("analyzer_agent", analyzer_agent)
builder.add_edge(START, "shortlist_agent")
builder.add_edge("shortlist_agent", "analyzer_agent")
builder.add_edge("analyzer_agent", END)
orchestrator = builder.compile(name="job_analysis")
