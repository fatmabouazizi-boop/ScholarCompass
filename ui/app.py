import os
import sys
import json
import streamlit as st

# Ensure the project root is in Python's import path when running from ui/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents.graph import build_scholar_graph

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="ScholarCompass | FourSight AI",
    page_icon="🧭",
    layout="wide"
)

# --- 2. SIDEBAR CONTROLS & SYSTEM STATUS ---
with st.sidebar:
    st.title("🧭 ScholarCompass")
    st.caption("By **FourSight AI** — PhD Bootcamp 'AI for Good'")
    st.divider()

    # Toggle for Low-Resource & Open-Access prioritization
    low_resource_mode = st.toggle(
        "🌱 Low-Resource & Open-Access Mode",
        value=True,
        help="Prioritizes free tools, open-access papers, and zero-APC journals."
    )

    st.divider()
    st.subheader("⚙️ Knowledge Base Status")

    # Check if local RAG vector store and ranking CSVs exist
    rag_ready = os.path.exists("chroma_db")
    sjr_ready = os.path.exists("data/rankings/scimago_sjr.csv")
    core_ready = os.path.exists("data/rankings/core_ranks.csv")

    st.write(f"{'✅' if rag_ready else '⚠️'} RAG Vector Store (`chroma_db`)")
    st.write(f"{'✅' if sjr_ready else '⚠️'} Scimago SJR Rankings (`scimago_sjr.csv`)")
    st.write(f"{'✅' if core_ready else '⚠️'} CORE Conference Ranks (`core_ranks.csv`)")

    if not rag_ready:
        st.info("Tip: Run `python rag/ingest.py` once to index AI tool guides.")

# --- 3. HELPER FUNCTION TO RENDER UNIFORM RESOURCE CARDS ---
def get_score_badge(score: int) -> str:
    """Returns a color-coded badge based on the Devil's Advocate reliability score."""
    if score >= 8:
        return f"🟢 **{score}/10 — Verified**"
    elif score >= 5:
        return f"🟡 **{score}/10 — Caution**"
    else:
        return f"🔴 **{score}/10 — High Risk**"

def is_fallback(item: dict) -> bool:
    """True if the Devil's Advocate or the workflow LLM call failed for this item."""
    return item.get("audit_status") == "fallback" or item.get("llm_status") == "fallback"

def render_resource_cards(items: list[dict], empty_message: str):
    """Renders structured cards with metadata and Devil's Advocate alerts."""
    if not items:
        st.info(empty_message)
        return

    for item in items:
        score = item.get("reliability_score", 7)
        not_audited = item.get("audit_status") == "fallback"
        badge = "⚪ **Not audited**" if not_audited else get_score_badge(score)
        alerts = item.get("critique_alerts", [])
        meta = item.get("raw_metadata", {})

        with st.container(border=True):
            col_title, col_score = st.columns([4, 1])
            with col_title:
                title = item.get("title", "Untitled")
                url = item.get("url", "")
                if url and not url.startswith("local://"):
                    st.markdown(f"### [{title}]({url})")
                else:
                    st.markdown(f"### {title}")
            with col_score:
                st.markdown(badge)

            # Display summary or generated prompt
            if item.get("llm_status") == "fallback":
                st.caption("⚠️ LLM unavailable: showing the raw guide text instead of a recommendation.")
            st.write(item.get("summary", ""))

            # Display key objective metadata badges inline
            meta_badges = []
            if "rank_or_quartile" in meta:
                meta_badges.append(f"🏅 **Rank:** {meta['rank_or_quartile']}")
            if "year" in meta and meta["year"]:
                meta_badges.append(f"📅 **Year:** {meta['year']}")
            if "citations" in meta:
                meta_badges.append(f"📚 **Citations:** {meta['citations']}")
            if "stars" in meta:
                meta_badges.append(f"⭐ **Stars:** {meta['stars']}")
            if "last_updated" in meta:
                meta_badges.append(f"🕒 **Updated:** {meta['last_updated']}")
            if "downloads" in meta:
                meta_badges.append(f"⬇️ **Downloads:** {meta['downloads']}")
            if "license" in meta:
                meta_badges.append(f"⚖️ **License:** {meta['license']}")
            if "is_open_access" in meta:
                oa_label = "Open Access" if meta["is_open_access"] else "Closed / Hybrid"
                meta_badges.append(f"🔓 **{oa_label}**")

            if meta_badges:
                st.caption(" | ".join(meta_badges))

            # Expandable Devil's Advocate Critique box
            with st.expander("😈 Devil's Advocate Methodological Audit", expanded=(score < 7 and not not_audited)):
                if not_audited:
                    st.error(f"Audit NOT performed. Reason: {item.get('audit_error') or 'LLM unavailable'}")
                elif alerts:
                    for alert in alerts:
                        st.warning(alert)
                else:
                    st.success("No critical methodological or maintenance issues detected.")

# --- 4. MAIN HEADER & SEARCH INPUT ---
st.title("🧭 ScholarCompass")
st.markdown(
    "Your **Multi-Agent & RAG Research Assistant** — connecting papers, datasets, code, "
    "AI workflows, and ranked journals with automated **Devil's Advocate** auditing."
)

query = st.text_area(
    "Enter your research topic, keywords, or draft abstract:",
    placeholder="Example: Deep learning for brain MRI tumor classification using Vision Transformers and CNNs...",
    height=100
)

search_clicked = st.button("🚀 Launch ScholarCompass", type="primary", use_container_width=True)

# --- 5. EXECUTE MULTI-AGENT WORKFLOW ---
if search_clicked:
    if not query.strip():
        st.error("Please enter a research topic or abstract first.")
    else:
        with st.spinner("🤖 Multi-Agent Crew working: Retrieving literature, checking Scimago/CORE ranks, querying RAG, and running Devil's Advocate audit..."):
            try:
                graph = build_scholar_graph()
                final_state = graph.invoke({
                    "query": query.strip(),
                    "low_resource_mode": low_resource_mode,
                    "papers": [],
                    "code_repos": [],
                    "datasets": [],
                    "ai_tools": [],
                    "journals": []
                })
                st.session_state["results"] = final_state
            except Exception as e:
                st.error(f"Execution error: {e}")

# --- 6. DISPLAY RESULTS & METRICS ---
if "results" in st.session_state:
    res = st.session_state["results"]

    papers = res.get("papers", [])
    repos = res.get("code_repos", [])
    datasets = res.get("datasets", [])
    journals = res.get("journals", [])
    ai_tools = res.get("ai_tools", [])

    all_items = papers + repos + datasets + journals + ai_tools
    total_count = len(all_items)

    # Only real audits count in the score and the warnings (fallback items are excluded)
    audited_items = [i for i in all_items if i.get("audit_status") != "fallback"]
    failed_items = [i for i in all_items if is_fallback(i)]
    avg_score = round(sum(i.get("reliability_score", 7) for i in audited_items) / max(len(audited_items), 1), 1)
    flagged_count = sum(1 for i in audited_items if i.get("reliability_score", 10) < 7)
    verified_venues = sum(1 for j in journals if j.get("raw_metadata", {}).get("ranking_verified"))

    st.divider()

    # Visible banner when the LLM failed (for example a Groq rate limit)
    if failed_items:
        reason = next((i.get("audit_error") or i.get("llm_error") for i in failed_items
                       if i.get("audit_error") or i.get("llm_error")), "LLM unavailable")
        st.warning(
            f"⚠️ The LLM was unavailable for {len(failed_items)} of {total_count} items. "
            "Those items are marked 'Not audited' and are excluded from the average score and the warnings count. "
            f"Reason: {reason}"
        )

    # Top Audit Summary Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Resources Found", total_count)
    m2.metric("Avg. Reliability Score", f"{avg_score} / 10" if audited_items else "n/a",
              help=f"Based on {len(audited_items)} audited of {total_count} items")
    m3.metric("Devil's Advocate Warnings", flagged_count)
    m4.metric("Verified Ranked Venues", verified_venues)

    # Self-correction trace: what the agents decided and why
    agent_log = res.get("agent_log", [])
    if agent_log:
        with st.expander(f"🧭 Agent decisions ({len(agent_log)} self-correction step(s))", expanded=True):
            for line in agent_log:
                st.write("• " + line)

    st.divider()

    # 5 Organized Tabs
    tab_papers, tab_code, tab_data, tab_journals, tab_ai = st.tabs([
        f"📄 Papers ({len(papers)})",
        f"💻 Code ({len(repos)})",
        f"📊 Datasets ({len(datasets)})",
        f"🎯 Target Journals ({len(journals)})",
        f"🤖 AI Workflows ({len(ai_tools)})"
    ])

    with tab_papers:
        render_resource_cards(papers, "No papers found for this query.")

    with tab_code:
        render_resource_cards(repos, "No GitHub repositories found for this query.")

    with tab_data:
        render_resource_cards(datasets, "No Hugging Face datasets found for this query.")

    with tab_journals:
        render_resource_cards(journals, "No matching journals found for this domain.")

    with tab_ai:
        render_resource_cards(ai_tools, "No AI workflow guides retrieved. Check chroma_db.")

    # Export Full Research Pack as JSON
    st.divider()
    st.download_button(
        label="📥 Download Complete Research Pack (JSON)",
        data=json.dumps(res, indent=2),
        file_name="scholarcompass_research_pack.json",
        mime="application/json"
    )
