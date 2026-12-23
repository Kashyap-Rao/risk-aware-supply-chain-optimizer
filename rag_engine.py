import os
import glob
import streamlit as st

SOPS_DIR = "sops"
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "supply_chain_sops"


@st.cache_resource(show_spinner="Loading SOP Knowledge Base...")
def build_or_load_vector_db():
    """Loads SOP markdown files, chunks them by section, and indexes them in ChromaDB."""
    import chromadb
    from chromadb.utils import embedding_functions

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef
    )

    # Only index if empty
    if collection.count() == 0:
        docs, metadatas, ids = [], [], []
        idx = 0
        for filepath in sorted(glob.glob(os.path.join(SOPS_DIR, "*.md"))):
            filename = os.path.basename(filepath)
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()

            # Split by H2 headings so each chunk is a self-contained policy rule
            sections = content.split("\n## ")
            title = sections[0].replace("# ", "").strip()

            for sec in sections[1:]:
                lines = sec.strip().split("\n", 1)
                heading = lines[0].strip()
                body = lines[1].strip() if len(lines) > 1 else ""
                chunk_text = f"{title} — {heading}\n{body}"

                docs.append(chunk_text)
                metadatas.append({"source": filename, "section": heading, "title": title})
                ids.append(f"sop_{idx}")
                idx += 1

        if docs:
            collection.add(documents=docs, metadatas=metadatas, ids=ids)

    return collection


def retrieve_sops(query: str, top_k: int = 3):
    """Returns top_k relevant SOP chunks with source metadata."""
    collection = build_or_load_vector_db()
    results = collection.query(query_texts=[query], n_results=top_k)

    hits = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        hits.append({
            "source": meta["source"],
            "section": meta["section"],
            "title": meta["title"],
            "content": doc
        })
    return hits


if __name__ == "__main__":
    # Quick local sanity test
    sample_query = "Delay probability is 0.78 for Cleats and stockout penalty is high. Should we expedite?"
    matches = retrieve_sops(sample_query, top_k=2)
    for m in matches:
        print(f"--- [{m['source']} | {m['section']}] ---")
        print(m["content"], "\n")
