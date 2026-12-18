import os
import shutil
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Define directory paths relative to the project root
DATA_DIR = "data/ai_tools"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "ai_tools_knowledge"

def build_vector_store():
    """Loads Markdown guides, splits them into chunks, and saves embeddings to ChromaDB."""
    # Step 1: Verify that the source data directory exists
    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"Directory not found: {DATA_DIR}")

    # Load all .md files using UTF-8 encoding and attach file paths as metadata
    loader = DirectoryLoader(
        DATA_DIR,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )
    documents = loader.load()
    if not documents:
        print("No Markdown files found in data/ai_tools/.")
        return

    # Simplify metadata so 'source' stores only the clean filename (e.g., 'claude_guide.md')
    for doc in documents:
        doc.metadata["source"] = os.path.basename(doc.metadata.get("source", "unknown"))

    # Step 2: Split documents into semantic chunks while keeping sections intact
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50,
        separators=["\n## ", "\n- ", "\n", " "]
    )
    chunks = text_splitter.split_documents(documents)

    # Step 3: Initialize lightweight local Hugging Face embeddings (runs on CPU, free)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Remove old vector database if it exists to prevent duplicate entries
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)

    # Step 4: Create and persist the ChromaDB vector store on disk
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME
    )

    print(f"Success: Indexed {len(documents)} guides into {len(chunks)} chunks inside '{CHROMA_DIR}/'.")

if __name__ == "__main__":
    build_vector_store()
