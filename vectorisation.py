import os
import json
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
import streamlit as st

OPENAI_API_KEY =  st.secrets["OPENAI_API_KEY"]
if not OPENAI_API_KEY:
    raise EnvironmentError(
        "Please set OPENAI_API_KEY in your environment (e.g. export OPENAI_API_KEY=sk-…)"
    )

base_dir = os.path.dirname(__file__)
DATASET_FOLDER = os.path.join(base_dir, "saved_data", "database")
CHROMA_PERSIST_DIR = os.path.join(base_dir, "chroma_db")

def extract_metadata_and_text(file_path):
    """Extract metadata and content from processed text files."""
    with open(file_path, encoding="utf-8") as f:
        text = f.read()

    # Split by the markers used in database_creation.py
    if "=== Metadata ===" in text and "=== Content ===" in text:
        parts = text.split("=== Content ===")
        if len(parts) == 2:
            metadata_str = parts[0].replace("=== Metadata ===", "").strip()
            content = parts[1].strip()

            # Parse JSON metadata
            try:
                metadata = json.loads(metadata_str)
            except:
                metadata = {"file_name": os.path.basename(file_path)}

            return [Document(page_content=content, metadata=metadata)]

    # Fallback: treat entire file as content
    return [Document(
        page_content=text,
        metadata={"file_name": os.path.basename(file_path)}
    )]

def load_and_process_all_documents(folder):
    docs = []
    for fn in sorted(os.listdir(folder)):
        if fn.lower().endswith(".txt"):
            print(f"→ Loading {fn}")
            docs.extend(extract_metadata_and_text(os.path.join(folder, fn)))
    print("Total documents extracted:", len(docs))
    return docs

def chunk_documents(docs, chunk_size=5000, chunk_overlap=500):
    """
    Chunk documents with a very large chunk size to keep entire PDFs together.
    Only splits if a document exceeds 50K characters.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=len
    )
    chunks = []
    for doc in docs:
        doc_chunks = splitter.split_text(doc.page_content)

        for i, txt in enumerate(doc_chunks):
            md = dict(doc.metadata)
            md["chunk"] = i

            # Add document title metadata for better retrieval
            file_name = md.get("file_name", "")
            if file_name:
                # Extract meaningful title from filename
                title = file_name.rsplit('.', 1)[0]  # Remove extension
                md["title"] = title

            # Sanitize non-primitive metadata
            safe_md = {}
            for key, val in md.items():
                if isinstance(val, (str, int, float, bool)) or val is None:
                    safe_md[key] = val
                else:
                    safe_md[key] = json.dumps(val)

            chunks.append(Document(
                page_content=txt,
                metadata=safe_md
            ))

    print("Total chunks created:", len(chunks))

    # Print chunk statistics
    chunk_lengths = [len(c.page_content) for c in chunks]
    print(f"Chunk size stats - Min: {min(chunk_lengths)}, Max: {max(chunk_lengths)}, Avg: {sum(chunk_lengths)//len(chunk_lengths)}")

    return chunks

def build_chroma_vectorstore(chunks, persist_dir):
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY, chunk_size=500)

    # Process in batches to avoid token limits
    batch_size = 100
    print(f"Processing {len(chunks)} chunks in batches of {batch_size}...")

    vectordb = None
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        print(f"Processing batch {i//batch_size + 1}/{(len(chunks)-1)//batch_size + 1} ({len(batch)} chunks)")

        if vectordb is None:
            # Create the vectorstore with the first batch
            vectordb = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                persist_directory=persist_dir,
                collection_name="RAG_Assistant",
            )
        else:
            # Add subsequent batches
            vectordb.add_documents(batch)

    vectordb.persist()
    print("Chroma DB persisted at", persist_dir)
    return vectordb

def main():
    docs = load_and_process_all_documents(DATASET_FOLDER)
    chunks = chunk_documents(docs)
    _ = build_chroma_vectorstore(chunks, CHROMA_PERSIST_DIR)

if __name__ == "__main__":
    main()