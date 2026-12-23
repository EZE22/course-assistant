"""Store chunk vectors and find the ones closest to a question."""

import math

from chunker import load_text, chunk_by_section
from embedder import embed_chunks, embed_query


def cosine_similarity(a, b):
    """Return how similar two vectors are, from -1 to 1 (higher is closer)."""
    dot = sum(x * y for x, y in zip(a, b))
    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(y * y for y in b))
    return dot / (length_a * length_b)


class VectorIndex:
    """Holds chunks with their vectors and searches them by meaning."""

    def __init__(self):
        self.chunks = []
        self.vectors = []

    def add_documents(self, chunks, vectors):
        """Store chunks and their matching vectors."""
        self.chunks.extend(chunks)
        self.vectors.extend(vectors)

    def search(self, query_vector, k=3):
        """Return the k chunks most similar to the query, best first."""
        scored = []
        for chunk, vector in zip(self.chunks, self.vectors):
            score = cosine_similarity(query_vector, vector)
            scored.append((chunk, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]


if __name__ == "__main__":
    chunks = chunk_by_section(load_text("data/syllabus.md"))
    index = VectorIndex()
    index.add_documents(chunks, embed_chunks(chunks))

    question = "When is the first quiz?"
    results = index.search(embed_query(question), k=3)

    print(f"Question: {question}\n")
    for chunk, score in results:
        heading = chunk.splitlines()[0]
        print(f"{score:.3f}  {heading}")