"""Turn syllabus chunks into embeddings with VoyageAI."""

import voyageai
from dotenv import load_dotenv

from chunker import load_text, chunk_by_section

load_dotenv()
client = voyageai.Client()


def embed_chunks(chunks):
    """Embed a list of document chunks and return a list of vectors."""
    result = client.embed(chunks, model="voyage-4", input_type="document")
    return result.embeddings

def embed_query(query):
    """Embed one search question and return its vector."""
    result = client.embed([query], model="voyage-4", input_type="query")
    return result.embeddings[0]

if __name__ == "__main__":
    text = load_text("data/syllabus.md")
    chunks = chunk_by_section(text)
    embeddings = embed_chunks(chunks)
    print(f"Chunks: {len(chunks)}")
    print(f"Embeddings: {len(embeddings)}")
    print(f"Numbers per embedding: {len(embeddings[0])}")
    print(f"First 5 numbers: {embeddings[0][:5]}")
    query_vector = embed_query("When is the first quiz?")
    print(f"Query numbers: {len(query_vector)}")