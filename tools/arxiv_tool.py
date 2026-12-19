import arxiv

def search_arxiv_papers(query: str, max_results: int = 5) -> list[dict]:
    """
    Fetches recent papers from ArXiv matching the query.
    Flags them explicitly as preprints for the Devil's Advocate Agent.
    Never raises: returns [] if ArXiv fails (long query, HTTP 500, no network).
    """
    # ArXiv returns HTTP 500 on very long queries (e.g., a pasted abstract)
    query = " ".join(query.split())[:200]

    try:
        client = arxiv.Client()
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance
        )

        papers = []
        for result in client.results(search):
            papers.append({
                "category": "paper",
                "title": result.title.replace("\n", " "),
                "url": result.entry_id,
                "summary": result.summary.replace("\n", " ")[:400] + "...",
                "raw_metadata": {
                    "published_date": result.published.strftime("%Y-%m-%d"),
                    "authors": [a.name for a in result.authors[:3]],
                    "venue": "ArXiv Preprint",
                    "is_peer_reviewed": False,
                    "is_open_access": True
                }
            })
        return papers
    except Exception as e:
        print(f"[ArXiv Warning] {e}")
        return []

# Quick local test
if __name__ == "__main__":
    print(search_arxiv_papers("brain MRI classification", max_results=2))
