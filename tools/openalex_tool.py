import os
import requests

BASE_URL = "https://openalex.org"
# Polite Pool User-Agent prevents 403 Forbidden errors on shared cloud IPs like Colab
HEADERS = {
    "User-Agent": "ScholarCompass/1.0 (mailto:fatma.bouazizi@enis.tn)"
}

def search_openalex_papers(query: str, max_results: int = 5) -> list[dict]:
    """Fetches peer-reviewed papers with citation counts and Open Access status."""
    params = {
        "search": query,
        "per-page": max_results,
        "filter": "type:article"
    }
    # Attach optional free OpenAlex API key if configured in .env
    if os.getenv("OPENALEX_API_KEY"):
        params["api_key"] = os.getenv("OPENALEX_API_KEY")

    try:
        response = requests.get(f"{BASE_URL}/works", params=params, headers=HEADERS, timeout=10)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        print(f"OpenAlex works warning: {e}")
        return []

    papers = []
    for work in data.get("results", []):
        primary_loc = work.get("primary_location") or {}
        source = primary_loc.get("source") or {}
        venue_name = source.get("display_name", "Unknown Venue")

        papers.append({
            "category": "paper",
            "title": work.get("title", "Untitled"),
            "url": work.get("doi") or work.get("id"),
            "summary": f"Published in {venue_name} ({work.get('publication_year')}). Citations: {work.get('cited_by_count', 0)}.",
            "raw_metadata": {
                "year": work.get("publication_year"),
                "citations": work.get("cited_by_count", 0),
                "venue": venue_name,
                "is_peer_reviewed": True,
                "is_open_access": work.get("open_access", {}).get("is_oa", False)
            }
        })
    return papers

def search_target_journals(domain_query: str, max_results: int = 5) -> list[dict]:
    """Finds active target journals in the given domain with APC fees and Open Access info."""
    params = {
        "search": domain_query,
        "per-page": max_results,
        "filter": "type:journal"
    }
    # Attach optional free OpenAlex API key if configured in .env
    if os.getenv("OPENALEX_API_KEY"):
        params["api_key"] = os.getenv("OPENALEX_API_KEY")

    try:
        response = requests.get(f"{BASE_URL}/sources", params=params, headers=HEADERS, timeout=10)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        print(f"OpenAlex sources warning: {e}")
        return []

    journals = []
    for src in data.get("results", []):
        apc = src.get("apc_usd")
        apc_text = "Free / No APC" if apc == 0 else (f"${apc} USD" if apc else "Hybrid / Check Website")

        journals.append({
            "category": "journal",
            "title": src.get("display_name", "Unknown Journal"),
            "url": src.get("homepage_url") or src.get("id"),
            "summary": f"Publisher: {src.get('host_organization_name', 'N/A')} | APC: {apc_text}",
            "raw_metadata": {
                "is_open_access": src.get("is_oa", False),
                "apc_usd": apc,
                "works_count": src.get("works_count", 0),
                "cited_by_count": src.get("cited_by_count", 0)
            }
        })
    return journals

# Quick local test
if __name__ == "__main__":
    print(search_target_journals("medical imaging", max_results=2))
