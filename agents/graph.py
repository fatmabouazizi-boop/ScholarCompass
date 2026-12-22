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
    REFINE_QUERY_SYSTEM_PROMPT,
    FEEDBACK_QUERY_SYSTEM_PROMPT,
    DEVILS_ADVOCATE_BATCH_SYSTEM_PROMPT,
)

load_dotenv()

FALLBACK_SCORE = 7
FALLBACK_ALERT = "Verify license, venue indexing, and last update date manually."

# --- Agentic loop settings (each loop runs at most once, to protect the LLM quota) ---
MAX_RETRIES = 1            # loop 1: rewrite the query when a search is sparse
MAX_FEEDBACK = 1           # loop 2: re-search when the critic finds many weak items
MIN_COUNTS = {"papers": 3, "code_repos": 1, "datasets": 1, "journals": 1}
WEAK_SCORE = 7             # a score below this is "weak"
WEAK_SHARE = 0.5           # a category is weak if at least half of its audited items are weak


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


def _item_key(item: dict) -> str:
    return (str(item.get("url") or "") or str(item.get("title") or "")).strip().lower()


def _merge(existing: list, new: list) -> list:
    """Append only the items that are not already in the list (same url or title)."""
    seen = {_item_key(i) for i in existing}
    merged = list(existing)
    for item in new:
        key = _item_key(item)
        if key and key not in seen:
            seen.add(key)
            merged.append(item)
    return merged


_STOP_WORDS = {
    "this", "that", "these", "those", "with", "from", "into", "have", "been", "which", "their",
    "than", "then", "were", "while", "where", "when", "what", "also", "both", "such", "using",
    "used", "use", "show", "shows", "results", "result", "paper", "propose", "proposed", "here",
    "within", "between", "across", "amongst", "other", "more", "most", "very", "each", "after",
}


def _keywords(text: str, n: int) -> str:
    words = [w for w in re.findall(r"[A-Za-z0-9\-]+", text)
             if len(w) > 3 and w.lower() not in _STOP_WORDS]
    return " ".join(words[:n])


def _ask_for_query(system_prompt: str, user_text: str) -> str:
    """One short LLM call that returns a clean search query, or '' on any failure."""
    try:
        res = get_llm().invoke([SystemMessage(content=system_prompt),
                                HumanMessage(content=user_text[:3000])])
        q = " ".join((res.content or "").replace('"', " ").split())
        if 3 <= len(q) <= 200:
            return q
    except Exception as e:
        print(f"[Query Warning] LLM query rewrite failed: {e}")
    return ""


@lru_cache(maxsize=64)
def make_search_query(text: str) -> str:
    """
    Turns a long abstract into a short search query (one LLM call, cached).
    Short inputs are returned unchanged.
    """
    text = " ".join(text.split())
    if len(text) <= 150:
        return text
    return _ask_for_query(SEARCH_QUERY_SYSTEM_PROMPT, text) or _keywords(text, 10)


def _count(state: dict, key: str) -> int:
    return len(state.get(key, []) or [])


# --- NODE 1: Literature, Code & Datasets (fills only the gaps on a retry) ---
def literature_and_resources_node(state: ScholarState) -> dict:
    query = state.get("search_query") or make_search_query(state["query"])
    retrying = state.get("retry_count", 0) > 0

    papers = list(state.get("papers", []) or [])
    repos = list(state.get("code_repos", []) or [])
    datasets = list(state.get("datasets", []) or [])

    if not retrying or len(papers) < MIN_COUNTS["papers"]:
        found = _safe(search_openalex_papers, query, max_results=3) + \
                _safe(search_arxiv_papers, query, max_results=3)
        papers = _merge(papers, found)
    if not retrying or len(repos) < MIN_COUNTS["code_repos"]:
        repos = _merge(repos, _safe(search_github_repos, query, max_results=4))
    if not retrying or len(datasets) < MIN_COUNTS["datasets"]:
        datasets = _merge(datasets, _safe(search_hf_datasets, query, max_results=4))

    return {"papers": papers, "code_repos": repos, "datasets": datasets}


# --- NODE 2: Publication Advisor (Journals + Scimago/CORE Rankings) ---
def publication_advisor_node(state: ScholarState) -> dict:
    query = state.get("search_query") or make_search_query(state["query"])

    raw_journals = list(state.get("journals", []) or [])
    if len(raw_journals) < MIN_COUNTS["journals"]:
        raw_journals = _merge(raw_journals, _safe(search_target_journals, query, max_results=5))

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

    return {"journals": enriched_journals, "papers": updated_papers}


# --- AGENTIC LOOP 1: sparse search -> the agent rewrites the query and searches again ---
def _sparse_categories(state: dict) -> list:
    return [k for k, minimum in MIN_COUNTS.items() if _count(state, k) < minimum]


def route_after_retrieval(state: ScholarState) -> str:
    if state.get("retry_count", 0) < MAX_RETRIES and _sparse_categories(state):
        return "refine_query"
    return "ai_workflow"


def refine_query_node(state: ScholarState) -> dict:
    sparse = _sparse_categories(state)
    old_query = state.get("search_query") or make_search_query(state["query"])
    new_query = _ask_for_query(
        REFINE_QUERY_SYSTEM_PROMPT,
        f"Topic: {state['query'][:1500]}\nLast query: {old_query}\nCategories with too few results: {', '.join(sparse)}"
    ) or _keywords(old_query, 3) or old_query

    log = list(state.get("agent_log", []) or [])
    log.append(f"Critic of coverage: too few results for {', '.join(sparse)}. "
               f"Query rewritten from \"{old_query}\" to \"{new_query}\" and the search was repeated.")
    return {"search_query": new_query,
            "retry_count": state.get("retry_count", 0) + 1,
            "agent_log": log}


# --- NODE 3: AI Workflow Advisor (RAG) ---
def ai_workflow_node(state: ScholarState) -> dict:
    query = state.get("search_query") or make_search_query(state["query"])
    llm = get_llm()

    try:
        rag_chunks = retrieve_ai_tools(query, top_k=3)
    except FileNotFoundError:
        rag_chunks = [{"source": "system", "content": "Run rag/ingest.py to load AI tool guides."}]

    prompt = AI_WORKFLOW_SYSTEM_PROMPT.replace("{query}", query)
    ai_recommendations = []
    for chunk in rag_chunks:
        llm_status, llm_error = "ok", ""
        try:
            response = llm.invoke([
                SystemMessage(content=prompt),
                HumanMessage(content=f"Source: {chunk['source']}\nContent:\n{chunk['content']}")
            ])
            summary = response.content
        except Exception as e:
            print(f"[Workflow Warning] {e}")
            summary = f"[Source: {chunk['source']}] {chunk['content']}"
            llm_status, llm_error = "fallback", str(e)[:200]
        ai_recommendations.append({
            "category": "ai_tool",
            "title": f"Workflow Recommendation ({chunk['source']})",
            "url": f"local://data/ai_tools/{chunk['source']}",
            "summary": summary,
            "llm_status": llm_status,
            "llm_error": llm_error,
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

        # Items already audited by a real LLM call are not audited again (saves quota on the 2nd pass)
        todo = [item for item in items if item.get("audit_status") != "ok"]

        if todo:
            payload = {
                "today": today,
                "user_query": state.get("search_query") or make_search_query(state["query"]),
                "low_resource_mode": low_res,
                "items": [
                    {
                        "index": i,
                        "category": item["category"],
                        "title": item["title"],
                        "raw_metadata": item["raw_metadata"],
                    }
                    for i, item in enumerate(todo)
                ],
            }

            decisions = {}
            batch_error = ""
            try:
                res = llm.invoke([
                    SystemMessage(content=DEVILS_ADVOCATE_BATCH_SYSTEM_PROMPT),
                    HumanMessage(content=json.dumps(payload, default=str))
                ])
                for d in _parse_audit_array(res.content):
                    decisions[int(d["index"])] = d
            except Exception as e:
                print(f"[Audit Warning] batch audit failed: {e}")
                batch_error = str(e)[:200]

            for i, item in enumerate(todo):
                d = decisions.get(i)
                try:
                    score = max(1, min(10, int(d["reliability_score"])))
                    alerts = d.get("critique_alerts") or ["Audit completed."]
                    item["reliability_score"] = score
                    item["critique_alerts"] = [str(a) for a in alerts][:3]
                    item["audit_status"] = "ok"
                    item["audit_error"] = ""
                except Exception:
                    # Marked "fallback" so the UI and the benchmark never count it as a real audit.
                    item["reliability_score"] = FALLBACK_SCORE
                    item["critique_alerts"] = [FALLBACK_ALERT]
                    item["audit_status"] = "fallback"
                    item["audit_error"] = batch_error or "Item missing or malformed in the audit reply"

        # Sort highest reliability score first
        return sorted(items, key=lambda x: x.get("reliability_score", 0), reverse=True)

    return {
        "papers": audit_list(state.get("papers", [])),
        "code_repos": audit_list(state.get("code_repos", [])),
        "datasets": audit_list(state.get("datasets", [])),
        "journals": audit_list(state.get("journals", [])),
        "ai_tools": audit_list(state.get("ai_tools", []))
    }


# --- AGENTIC LOOP 2: critic finds many weak items -> the agent searches again, then the critic audits the new ones ---
def _weak_categories(state: dict) -> list:
    weak = []
    for key in ("papers", "code_repos", "datasets"):
        audited = [i for i in state.get(key, []) or [] if i.get("audit_status") == "ok"]
        low = [i for i in audited if i.get("reliability_score", 10) < WEAK_SCORE]
        if len(audited) >= 2 and len(low) / len(audited) >= WEAK_SHARE:
            weak.append(key)
    return weak


def route_after_audit(state: ScholarState) -> str:
    if state.get("feedback_count", 0) < MAX_FEEDBACK and _weak_categories(state):
        return "stricter_search"
    return "end"


def stricter_search_node(state: ScholarState) -> dict:
    weak = _weak_categories(state)
    old_query = state.get("search_query") or make_search_query(state["query"])
    new_query = _ask_for_query(
        FEEDBACK_QUERY_SYSTEM_PROMPT,
        f"Topic: {state['query'][:1500]}\nLast query: {old_query}\nWeak categories: {', '.join(weak)}"
    ) or f"{old_query} benchmark survey"

    update = {}
    added = {}
    if "papers" in weak:
        new_papers = _safe(search_openalex_papers, new_query, max_results=3) + \
                     _safe(search_arxiv_papers, new_query, max_results=3)
        for paper in new_papers:  # same ranking check as in the Publication Advisor
            rank_info = verify_venue_ranking(paper["raw_metadata"].get("venue", ""))
            paper["raw_metadata"]["ranking_verified"] = rank_info["is_verified"]
            paper["raw_metadata"]["rank_or_quartile"] = rank_info["rank_or_quartile"]
        merged = _merge(state.get("papers", []), new_papers)
        added["papers"] = len(merged) - len(state.get("papers", []))
        update["papers"] = merged
    if "code_repos" in weak:
        merged = _merge(state.get("code_repos", []), _safe(search_github_repos, new_query, max_results=4))
        added["code_repos"] = len(merged) - len(state.get("code_repos", []))
        update["code_repos"] = merged
    if "datasets" in weak:
        merged = _merge(state.get("datasets", []), _safe(search_hf_datasets, new_query, max_results=4))
        added["datasets"] = len(merged) - len(state.get("datasets", []))
        update["datasets"] = merged

    log = list(state.get("agent_log", []) or [])
    log.append(f"Critic feedback: many weak items in {', '.join(weak)}. New query \"{new_query}\" "
               f"added {sum(added.values())} new candidates ({added}); they were audited too.")
    update.update({"search_query": new_query,
                   "feedback_count": state.get("feedback_count", 0) + 1,
                   "agent_log": log})
    return update


# --- BUILD LANGGRAPH WORKFLOW ---
def build_scholar_graph():
    workflow = StateGraph(ScholarState)

    workflow.add_node("literature_and_resources", literature_and_resources_node)
    workflow.add_node("publication_advisor", publication_advisor_node)
    workflow.add_node("refine_query", refine_query_node)
    workflow.add_node("ai_workflow", ai_workflow_node)
    workflow.add_node("devils_advocate", devils_advocate_node)
    workflow.add_node("stricter_search", stricter_search_node)

    workflow.set_entry_point("literature_and_resources")
    workflow.add_edge("literature_and_resources", "publication_advisor")

    # Loop 1: sparse results -> rewrite query -> search again (max 1 time)
    workflow.add_conditional_edges(
        "publication_advisor", route_after_retrieval,
        {"refine_query": "refine_query", "ai_workflow": "ai_workflow"}
    )
    workflow.add_edge("refine_query", "literature_and_resources")

    workflow.add_edge("ai_workflow", "devils_advocate")

    # Loop 2: many weak audits -> search again -> audit the new items (max 1 time)
    workflow.add_conditional_edges(
        "devils_advocate", route_after_audit,
        {"stricter_search": "stricter_search", "end": END}
    )
    workflow.add_edge("stricter_search", "devils_advocate")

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
    print("\n".join(result.get("agent_log", [])) or "No self-correction was needed.")
    print(json.dumps(result["journals"][:1], indent=2))
