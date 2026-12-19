import os
import requests

HEADERS = {
    "User-Agent": "ScholarCompass/1.0 (mailto:fatma.bouazizi@enis.tn)"
}

def search_openalex_papers(query: str, max_results: int = 4) -> list[dict]:
    # Use api.openalex.org/works (not openalex.org) to return JSON instead of HTML
    url = "https://api.openalex.org/works"
    params = {
        "search": query,
        "per-page": max_results,
        "filter": "type:article",
        "mailto": "fatma.bouazizi@enis.tn"
    }
    if os.getenv("OPENALEX_API_KEY"):
        params["api_key"] = os.getenv("OPENALEX_API_KEY")

    try:
        response = requests.get(url, params=params, headers=HEADERS, timeout=15)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        print(f"[OpenAlex Papers Warning] {e}")
        return []

    results = []
    for work in data.get("results", []):
        oa_info = work.get("open_access", {})
        primary_loc = work.get("primary_location") or {}
        source = primary_loc.get("source") or {}
        venue_name = source.get("display_name", "Unknown Venue")

        results.append({
            "category": "paper",
            "title": work.get("title", "Untitled"),
            "url": oa_info.get("oa_url") or work.get("doi") or work.get("id", ""),
            "summary": f"Published in {venue_name} ({work.get('publication_year', 'N/A')}). Citations: {work.get('cited_by_count', 0)}.",
            "raw_metadata": {
                "year": work.get("publication_year"),
                "citations": work.get("cited_by_count", 0),
                "venue": venue_name,
                "is_peer_reviewed": True,
                "is_open_access": oa_info.get("is_oa", False)
            }
        })
    return results


# Renamed to match import in agents/graph.py
def _query_variants(domain_query: str) -> list[str]:
    """Full query first, then shorter keyword sets (the /sources search only matches journal names)."""
    stop = {"for", "and", "the", "using", "with", "of", "in", "on", "to", "a", "an", "by", "from"}
    words = [w for w in domain_query.replace(",", " ").split() if w.lower() not in stop]
    variants = [domain_query]
    if len(words) > 3:
        variants.append(" ".join(words[:3]))
    if len(words) > 2:
        variants.append(" ".join(words[:2]))
    if words:
        variants.append(words[0])
    seen, unique = set(), []
    for v in variants:
        if v not in seen:
            seen.add(v)
            unique.append(v)
    return unique

def search_target_journals(domain_query: str, max_results: int = 5) -> list[dict]:
    url = "https://api.openalex.org/sources"
    data = {}
    for q in _query_variants(domain_query):
        params = {
            "search": q,
            "per-page": max_results,
            "filter": "type:journal",
            "mailto": "fatma.bouazizi@enis.tn"
        }
        if os.getenv("OPENALEX_API_KEY"):
            params["api_key"] = os.getenv("OPENALEX_API_KEY")
        try:
            response = requests.get(url, params=params, headers=HEADERS, timeout=15)
            response.raise_for_status()
            data = response.json()
        except Exception as e:
            print(f"[OpenAlex Venues Warning] {e}")
            return []
        if data.get("results"):
            break

    journals = []
    for src in data.get("results", []):
        apc = src.get("apc_usd")
        apc_text = "Free / No APC" if apc == 0 else (f"${apc} USD" if apc else "Hybrid / Check Website")

        journals.append({
            "category": "journal",
            "title": src.get("display_name", "Unknown Journal"),
            "url": src.get("homepage_url") or src.get("id", ""),
            "summary": f"Publisher: {src.get('host_organization_name', 'N/A')} | APC: {apc_text}",
            "raw_metadata": {
                "is_open_access": src.get("is_oa", False),
                "apc_usd": apc,
                "works_count": src.get("works_count", 0),
                "cited_by_count": src.get("cited_by_count", 0)
            }
        })
    return journals
