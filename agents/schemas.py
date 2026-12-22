from typing import TypedDict, List, Dict, Any
from pydantic import BaseModel, Field

class ResourceItem(BaseModel):
    """Unified schema for every retrieved resource (paper, code, dataset, AI tool, journal)."""
    category: str = Field(description="One of: paper, code, dataset, ai_tool, journal")
    title: str = Field(description="Exact title of the resource or venue")
    url: str = Field(description="Direct verified URL")
    summary: str = Field(description="Description, relevance note, or generated prompt")
    raw_metadata: Dict[str, Any] = Field(default_factory=dict, description="Objective API/CSV metrics")
    reliability_score: int = Field(default=10, ge=1, le=10, description="Score 1-10 from Devil's Advocate")
    critique_alerts: List[str] = Field(default_factory=list, description="Warnings from Devil's Advocate")

class AuditDecision(BaseModel):
    """Structured output expected from the Devil's Advocate LLM for a single item."""
    reliability_score: int = Field(ge=1, le=10, description="Objective score from 1 to 10")
    critique_alerts: List[str] = Field(description="1 to 3 short, concrete methodological warnings")

class ScholarState(TypedDict):
    """Shared state passed across nodes in the LangGraph workflow."""
    query: str
    low_resource_mode: bool
    papers: List[Dict[str, Any]]
    code_repos: List[Dict[str, Any]]
    datasets: List[Dict[str, Any]]
    ai_tools: List[Dict[str, Any]]
    journals: List[Dict[str, Any]]
    # --- Agentic loop control (optional keys, filled by the agents) ---
    search_query: str          # query rewritten by the agent after a sparse search
    retry_count: int           # self-correction loop 1: query rewrite
    feedback_count: int        # self-correction loop 2: critic feedback re-search
    agent_log: List[str]       # human-readable trace of the agents' decisions
