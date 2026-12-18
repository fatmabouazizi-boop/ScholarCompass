import os
import pandas as pd

SJR_PATH = "data/rankings/scimago_sjr.csv"
CORE_PATH = "data/rankings/core_ranks.csv"

def verify_venue_ranking(venue_name: str) -> dict:
    """
    Checks if a journal or conference exists in Scimago (SJR) or CORE CSVs.
    Returns official rank/quartile and verification status for the Devil's Advocate Agent.
    """
    result = {
        "venue_queried": venue_name,
        "is_verified": False,
        "source": None,
        "rank_or_quartile": "Unranked / Not Found",
        "sjr_score": None
    }

    if not venue_name or "arxiv" in venue_name.lower():
        result["rank_or_quartile"] = "Preprint (Not Peer-Reviewed)"
        return result

    clean_name = venue_name.strip().lower()

    # 1. Search Scimago Journal Rank (SJR) CSV (uses ';' delimiter)
    if os.path.exists(SJR_PATH):
        try:
            df_sjr = pd.read_csv(SJR_PATH, sep=";", on_bad_lines="skip", low_memory=False)
            if "Title" in df_sjr.columns:
                matches = df_sjr[df_sjr["Title"].astype(str).str.lower() == clean_name]
                if matches.empty:
                    matches = df_sjr[df_sjr["Title"].astype(str).str.lower().str.contains(clean_name, regex=False)]
                if not matches.empty:
                    row = matches.iloc[0]
                    result["is_verified"] = True
                    result["source"] = "Scimago (SJR)"
                    result["rank_or_quartile"] = str(row.get("SJR Best Quartile", "N/A"))
                    result["sjr_score"] = str(row.get("SJR", "N/A"))
                    return result
        except Exception as e:
            print(f"Warning reading SJR CSV: {e}")

    # 2. Search CORE Conference Rankings CSV
    if os.path.exists(CORE_PATH):
        try:
            df_core = pd.read_csv(CORE_PATH, on_bad_lines="skip")
            # CORE CSVs typically have columns: ID, Title, Acronym, Source, Rank
            title_col = next((c for c in df_core.columns if "title" in c.lower()), df_core.columns[1])
            rank_col = next((c for c in df_core.columns if "rank" in c.lower()), df_core.columns[4])

            matches = df_core[df_core[title_col].astype(str).str.lower().str.contains(clean_name, regex=False)]
            if not matches.empty:
                row = matches.iloc[0]
                result["is_verified"] = True
                result["source"] = "CORE"
                result["rank_or_quartile"] = f"CORE {row.get(rank_col, 'N/A')}"
                return result
        except Exception as e:
            print(f"Warning reading CORE CSV: {e}")

    return result

# Quick local test
if __name__ == "__main__":
    print(verify_venue_ranking("IEEE Transactions on Medical Imaging"))
