import os
import requests
from dotenv import load_dotenv

load_dotenv()

def search_github_repos(query: str, max_results: int = 5) -> list[dict]:
    """
    Searches GitHub repositories and extracts stars, last update date, and open issues.
    """
    url = " https://api.github.com/search/repositories"
    headers = {"Accept": "application/vnd.github.v3+json"}
    token = os.getenv("GITHUB_TOKEN")
    if token and token != "optional_github_token_here":
        headers["Authorization"] = f"token {token}"

    params = {
        "q": query,
        "sort": "stars",
        "order": "desc",
        "per_page": max_results
    }
    response = requests.get(url, headers=headers, params=params, timeout=10)
    response.raise_for_status()
    items = response.json().get("items", [])

    repos = []
    for repo in items:
        repos.append({
            "category": "code",
            "title": repo.get("full_name"),
            "url": repo.get("html_url"),
            "summary": repo.get("description") or "No description provided.",
            "raw_metadata": {
                "stars": repo.get("stargazers_count", 0),
                "last_updated": repo.get("updated_at", "")[:10],
                "open_issues": repo.get("open_issues_count", 0),
                "language": repo.get("language", "Unknown"),
                "license": (repo.get("license") or {}).get("spdx_id", "No License")
            }
        })
    return repos

# Quick local test
if __name__ == "__main__":
    print(search_github_repos("brain MRI segmentation", max_results=2))
