%%writefile tools/openalex_tool.py
import requests

HEADERS = {
    "User-Agent": "ScholarCompass/1.0 (mailto:fatma.bouazizi@enis.tn)"
}

def search_openalex_papers(query: str, max_results: int = 4) -> list[dict]:
    url = "https://openalex.org"
    params = {
        "search": query,
        "per-page": max_results,
        "filter": "type:article",
        "mailto": "fatma.bouazizi@enis.tn"
    }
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

        results.append({
            "category": "paper",
            "title": work.get("title", "Untitled"),
            "url": oa_info.get("oa_url") or work.get("doi") or work.get("id", ""),
            "summary": f"Published in {source.get('display_name', 'Unknown Venue')} ({work.get('publication_year', 'N/A')}). Citations: {work.get('cited_by_count', 0)}.",
            "raw_metadata": {
                "cited_by_count": work.get("cited_by_count", 0),
                "publication_year": work.get("publication_year"),
                "is_oa": oa_info.get("is_oa", False),
                "venue": source.get("display_name", "Unknown")
            }
        })
    return results


def search_openalex_venues(query: str, max_results: int = 4) -> list[dict]:
    url = "https://openalex.org"
    params = {
        "search": query,
        "per-page": max_results,
        "filter": "type:journal",
        "mailto": "fatma.bouazizi@enis.tn"
    }
    try:
        response = requests.get(url, params=params, headers=HEADERS, timeout=15)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        print(f"[OpenAlex Venues Warning] {e}")
        return []

    venues = []
    for src in data.get("results", []):
        summary_stats = src.get("summary_stats") or {}
        venues.append({
            "name": src.get("display_name", "Unknown Journal"),
            "issn": src.get("issn_l", "N/A"),
            "publisher": src.get("host_organization_name", "Unknown Publisher"),
            "is_oa": src.get("is_oa", False),
            "apc_usd": src.get("apc_usd"),
            "h_index": summary_stats.get("h_index", 0),
            "two_yr_mean_citedness": round(summary_stats.get("2yr_mean_citedness", 0.0), 2),
            "url": src.get("homepage_url") or src.get("id", "")
        })
    return venues
