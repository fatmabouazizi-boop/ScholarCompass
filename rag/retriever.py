import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Must match the exact paths and collection name used in rag/ingest.py
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "ai_tools_knowledge"

def retrieve_ai_tools(query: str, top_k: int = 3) -> list[dict]:
    """
    Retrieves the top_k most relevant AI tool chunks and their exact source filenames.
    """
    # Check if the vector store has been built first
    if not os.path.exists(CHROMA_DIR):
        raise FileNotFoundError(
            f"Vector store '{CHROMA_DIR}' not found. Run 'python rag/ingest.py' first."
        )

    # Load the exact same embedding model used during ingestion
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Connect to the persisted ChromaDB collection
    vector_store = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )

    # Perform similarity search to find the closest matching guide chunks
    results = vector_store.similarity_search(query, k=top_k)

    # Format output cleanly with mandatory source attribution
    formatted_results = []
    for doc in results:
        formatted_results.append({
            "source": doc.metadata.get("source", "unknown"),
            "content": doc.page_content
        })

    return formatted_results

# Quick local test block
if __name__ == "__main__":
    sample_query = "How can I safely analyze multiple PDF papers without hallucinations?"
    matches = retrieve_ai_tools(sample_query, top_k=2)
    for idx, item in enumerate(matches, 1):
        print(f"\n--- Result {idx} [Source: {item['source']}] ---")
        print(item["content"])
