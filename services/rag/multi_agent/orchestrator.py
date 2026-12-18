from langgraph.graph import END, START, StateGraph

from .schemas import OrchestratorState, ShortlistRequest, ShortlistResult
from .agents.shortlist import shortlist_agent

builder = StateGraph(OrchestratorState, input_schema=ShortlistRequest, output_schema=ShortlistResult)
builder.add_node("shortlist_agent", shortlist_agent)
builder.add_edge(START, "shortlist_agent")
builder.add_edge("shortlist_agent", END)
orchestrator = builder.compile(name="shortlist_orchestrator")
