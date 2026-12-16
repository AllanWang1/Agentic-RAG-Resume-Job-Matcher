from langgraph.graph import END, START, StateGraph

from .schemas import OrchestratorState, ShortlistRequest, ShortlistResult
from .shortlist import prepare_retrieval, retrieve_shortlist

builder = StateGraph(OrchestratorState, input_schema=ShortlistRequest, output_schema=ShortlistResult)
builder.add_node("prepare_retrieval", prepare_retrieval)
builder.add_node("retrieve_shortlist", retrieve_shortlist)
builder.add_edge(START, "prepare_retrieval")
builder.add_edge("prepare_retrieval", "retrieve_shortlist")
builder.add_edge("retrieve_shortlist", END)
orchestrator = builder.compile(name="shortlist_orchestrator")
