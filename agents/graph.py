import os
import json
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
from agents.prompts import AI_WORKFLOW_SYSTEM_PROMPT, DEVILS_ADVOCATE_SYSTEM_PROMPT

load_dotenv()

def get_llm():
    """
    Initializes an OpenAI-compatible chat model.
    Works with OpenAI, Groq (base_url='https://groq.com'), or local Ollama.
    """
    return ChatOpenAI(
        api_key=os.getenv("LLM_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL", "https://groq.com"),
        model=os.getenv("LLM_MODEL_NAME", "llama-3.3-70b-versatile"),
        temperature=0.1
    )

# --- NODE 1: Literature, Code & Datasets ---
def literature_and_resources_node(state: ScholarState) -> dict:
    query = state["query"]
    arxiv_papers = search_arxiv_papers(query, max_results=3)
    oa_papers = search_openalex_papers(query, max_results=3)
    repos = search_github_repos(query, max_results=4)
    datasets = search_hf_datasets(query, max_results=4)

    return {
        "papers": oa_papers + arxiv_papers,
        "code_repos": repos,
        "datasets": datasets
    }

# --- NODE 2: Publication Advisor (Journals + Scimago/CORE Rankings) ---
def publication_advisor_node(state: ScholarState) -> dict:
    query = state["query"]
    raw_journals = search_target_journals(query, max_results=5)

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
    query = state["query"]
    llm = get_llm()

    try:
        rag_chunks = retrieve_ai_tools(query, top_k=3)
    except FileNotFoundError:
        rag_chunks = [{"source": "system", "content": "Run rag/ingest.py to load AI tool guides."}]

    ai_recommendations = []
    for chunk in rag_chunks:
        prompt = AI_WORKFLOW_SYSTEM_PROMPT.format(query=query)
        response = llm.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content=f"Source: {chunk['source']}\nContent:\n{chunk['content']}")
        ])
        ai_recommendations.append({
            "category": "ai_tool",
            "title": f"Workflow Recommendation ({chunk['source']})",
            "url": f"local://data/ai_tools/{chunk['source']}",
            "summary": response.content,
            "raw_metadata": {"source_file": chunk["source"]}
        })

    return {"ai_tools": ai_recommendations}

# --- NODE 4: Devil's Advocate Critic Agent ---
def devils_advocate_node(state: ScholarState) -> dict:
    llm = get_llm()
    low_res = state.get("low_resource_mode", False)

    def audit_list(items: list) -> list:
        audited = []
        for item in items:
            payload = {
                "category": item["category"],
                "title": item["title"],
                "raw_metadata": item["raw_metadata"],
                "low_resource_mode": low_res,
                "user_query": state["query"]
            }
            try:
                res = llm.invoke([
                    SystemMessage(content=DEVILS_ADVOCATE_SYSTEM_PROMPT),
                    HumanMessage(content=json.dumps(payload))
                ])
                # Parse JSON safely
                clean_json = res.content.strip().removeprefix("```json").removesuffix("```").strip()
                parsed = json.loads(clean_json)
                item["reliability_score"] = int(parsed.get("reliability_score", 7))
                item["critique_alerts"] = parsed.get("critique_alerts", ["Audit completed."])
            except Exception:
                # Fallback deterministic check if LLM JSON parsing fails
                item["reliability_score"] = 7
                item["critique_alerts"] = ["Verify license, venue indexing, and last update date manually."]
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
