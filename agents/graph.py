import os
import re
import json
from datetime import date
from functools import lru_cache
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

# Import local modules from Steps 3 & 4
from rag.retriever import retrieve_ai_tools
from tools.arxiv_tool import search_arxiv_papers
from tools.openalex_tool import search_openalex_papers, search_target_journals
from tools.rankings_tool import verify_venue_ranking
from tools.github_tool import search_github_repos
from tools.huggingface_tool import search_hf_datasets
from agents.schemas import ScholarState
from agents.prompts import (
    AI_WORKFLOW_SYSTEM_PROMPT,
    SEARCH_QUERY_SYSTEM_PROMPT,
    DEVILS_ADVOCATE_BATCH_SYSTEM_PROMPT,
)

load_dotenv()

FALLBACK_SCORE = 7
FALLBACK_ALERT = "Verify license, venue indexing, and last update date manually."


def get_llm():
    """
    Initializes an OpenAI-compatible chat model.
    Works with OpenAI, Groq (base_url='https://api.groq.com/openai/v1'), or local Ollama.
    """
    return ChatOpenAI(
        api_key=(os.getenv("LLM_API_KEY") or "").strip(),
        base_url=(os.getenv("LLM_BASE_URL") or "https://api.groq.com/openai/v1").strip(),
        model=(os.getenv("LLM_MODEL_NAME") or "openai/gpt-oss-120b").strip(),
        temperature=0.1
    )


def _safe(fn, *args, **kwargs) -> list:
    """Run a search tool; one failing API must never stop the whole pipeline."""
    try:
        return fn(*args, **kwargs) or []
    except Exception as e:
        print(f"[Tool Warning] {getattr(fn, '__name__', 'tool')}: {e}")
        return []


_STOP_WORDS = {
    "this", "that", "these", "those", "with", "from", "into", "have", "been", "which", "their",
    "than", "then", "were", "while", "where", "when", "what", "also", "both", "such", "using",
    "used", "use", "show", "shows", "results", "result", "paper", "propose", "proposed", "here",
    "within", "between", "across", "amongst", "other", "more", "most", "very", "each", "after",
}


@lru_cache(maxsize=64)
def make_search_query(text: str) -> str:
    """
    Turns a long abstract into a short search query (one LLM call, cached).
    Short inputs are returned unchanged.
    """
    text = " ".join(text.split())
    if len(text) <= 150:
        return text

    try:
        res = get_llm().invoke([
            SystemMessage(content=SEARCH_QUERY_SYSTEM_PROMPT),
            HumanMessage(content=text[:3000])
        ])
        q = " ".join((res.content or "").replace('"', " ").split())
        if 3 <= len(q) <= 200:
            return q
    except Exception as e:
        print(f"[Query Warning] LLM keyword extraction failed: {e}")

    # Fallback without LLM: first 10 content words of the text
    words = [w for w in re.findall(r"[A-Za-z0-9\-]+", text)
             if len(w) > 3 and w.lower() not in _STOP_WORDS]
    return " ".join(words[:10])


# --- NODE 1: Literature, Code & Datasets ---
def literature_and_resources_node(state: ScholarState) -> dict:
    query = make_search_query(state["query"])
    arxiv_papers = _safe(search_arxiv_papers, query, max_results=3)
    oa_papers = _safe(search_openalex_papers, query, max_results=3)
    repos = _safe(search_github_repos, query, max_results=4)
    datasets = _safe(search_hf_datasets, query, max_results=4)

    return {
        "papers": oa_papers + arxiv_papers,
        "code_repos": repos,
        "datasets": datasets
    }


# --- NODE 2: Publication Advisor (Journals + Scimago/CORE Rankings) ---
def publication_advisor_node(state: ScholarState) -> dict:
    query = make_search_query(state["query"])
    raw_journals = _safe(search_target_journals, query, max_results=5)

    enriched_journals = []
    for journal in raw_journals:
        rank_info = verify_venue_ranking(journal["title"])
        journal["raw_metadata"]["ranking_verified"] = rank_info["is_verified"]
        journal["raw_metadata"]["rank_or_quartile"] = rank_info["rank_or_quartile"]
        journal["raw_metadata"]["ranking_source"] = rank_info["source"]
        enriched_journals.append(journal)

    # Also verify rankings for retrieved peer-reviewed papers
    updated_papers = []
    for paper in state.get("papers", []):
        venue = paper["raw_metadata"].get("venue", "")
        rank_info = verify_venue_ranking(venue)
        paper["raw_metadata"]["ranking_verified"] = rank_info["is_verified"]
        paper["raw_metadata"]["rank_or_quartile"] = rank_info["rank_or_quartile"]
        updated_papers.append(paper)

    return {
        "journals": enriched_journals,
        "papers": updated_papers
    }


# --- NODE 3: AI Workflow Advisor (RAG) ---
def ai_workflow_node(state: ScholarState) -> dict:
    query = make_search_query(state["query"])
    llm = get_llm()

    try:
        rag_chunks = retrieve_ai_tools(query, top_k=3)
    except FileNotFoundError:
        rag_chunks = [{"source": "system", "content": "Run rag/ingest.py to load AI tool guides."}]

    prompt = AI_WORKFLOW_SYSTEM_PROMPT.replace("{query}", query)
    ai_recommendations = []
    for chunk in rag_chunks:
        try:
            response = llm.invoke([
                SystemMessage(content=prompt),
                HumanMessage(content=f"Source: {chunk['source']}\nContent:\n{chunk['content']}")
            ])
            summary = response.content
        except Exception as e:
            print(f"[Workflow Warning] {e}")
            summary = f"[Source: {chunk['source']}] {chunk['content']}"
        ai_recommendations.append({
            "category": "ai_tool",
            "title": f"Workflow Recommendation ({chunk['source']})",
            "url": f"local://data/ai_tools/{chunk['source']}",
            "summary": summary,
            "raw_metadata": {"source_file": chunk["source"]}
        })

    return {"ai_tools": ai_recommendations}


# --- NODE 4: Devil's Advocate Critic Agent (batched: 1 LLM call per category) ---
def _parse_audit_array(text: str) -> list:
    """Extract the JSON array from the model reply (handles code fences and extra text)."""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("No JSON array in model reply")
    return json.loads(text[start:end + 1])


def devils_advocate_node(state: ScholarState) -> dict:
    llm = get_llm()
    low_res = state.get("low_resource_mode", False)
    today = date.today().isoformat()

    def audit_list(items: list) -> list:
        if not items:
            return []

        payload = {
            "today": today,
            "user_query": make_search_query(state["query"]),
            "low_resource_mode": low_res,
            "items": [
                {
                    "index": i,
                    "category": item["category"],
                    "title": item["title"],
                    "raw_metadata": item["raw_metadata"],
                }
                for i, item in enumerate(items)
            ],
        }

        decisions = {}
        try:
            res = llm.invoke([
                SystemMessage(content=DEVILS_ADVOCATE_BATCH_SYSTEM_PROMPT),
                HumanMessage(content=json.dumps(payload, default=str))
            ])
            for d in _parse_audit_array(res.content):
                decisions[int(d["index"])] = d
        except Exception as e:
            print(f"[Audit Warning] batch audit failed: {e}")

        audited = []
        for i, item in enumerate(items):
            d = decisions.get(i)
            try:
                score = max(1, min(10, int(d["reliability_score"])))
                alerts = d.get("critique_alerts") or ["Audit completed."]
                item["reliability_score"] = score
                item["critique_alerts"] = [str(a) for a in alerts][:3]
            except Exception:
                # Fallback if this item was missing or malformed in the batch reply
                item["reliability_score"] = FALLBACK_SCORE
                item["critique_alerts"] = [FALLBACK_ALERT]
            audited.append(item)

        # Sort highest reliability score first
        return sorted(audited, key=lambda x: x["reliability_score"], reverse=True)

    return {
        "papers": audit_list(state.get("papers", [])),
        "code_repos": audit_list(state.get("code_repos", [])),
        "datasets": audit_list(state.get("datasets", [])),
        "journals": audit_list(state.get("journals", [])),
        "ai_tools": audit_list(state.get("ai_tools", []))
    }


# --- BUILD LANGGRAPH WORKFLOW ---
def build_scholar_graph():
    workflow = StateGraph(ScholarState)

    workflow.add_node("literature_and_resources", literature_and_resources_node)
    workflow.add_node("publication_advisor", publication_advisor_node)
    workflow.add_node("ai_workflow", ai_workflow_node)
    workflow.add_node("devils_advocate", devils_advocate_node)

    workflow.set_entry_point("literature_and_resources")
    workflow.add_edge("literature_and_resources", "publication_advisor")
    workflow.add_edge("publication_advisor", "ai_workflow")
    workflow.add_edge("ai_workflow", "devils_advocate")
    workflow.add_edge("devils_advocate", END)

    return workflow.compile()


# Quick end-to-end test
if __name__ == "__main__":
    app = build_scholar_graph()
    result = app.invoke({
        "query": "brain MRI tumor classification",
        "low_resource_mode": True,
        "papers": [],
        "code_repos": [],
        "datasets": [],
        "ai_tools": [],
        "journals": []
    })
    print(json.dumps(result["journals"][:1], indent=2))
