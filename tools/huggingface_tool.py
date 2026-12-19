%%writefile /content/ScholarCompass/tools/huggingface_tool.py
from huggingface_hub import HfApi

def search_hf_datasets(query: str, max_results: int = 4) -> list[dict]:
    api = HfApi()
    datasets = api.list_datasets(search=query, limit=max_results, sort="downloads", direction=-1)

    results = []
    for ds in datasets:
        tags = ds.tags or []
        license_tag = next((t.replace("license:", "") for t in tags if t.startswith("license:")), "Unknown")

        results.append({
            "category": "dataset",
            "title": ds.id,
            "url": f"https://huggingface.co{ds.id}",
            "summary": f"Hugging Face dataset ({ds.downloads or 0} downloads). License: {license_tag}.",
            "raw_metadata": {
                "downloads": ds.downloads or 0,
                "likes": ds.likes or 0,
                "license": license_tag,
                "tags": tags[:5]
            }
        })
    return results

