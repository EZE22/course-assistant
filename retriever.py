"""Hybrid search: combine vector search and BM25 with Reciprocal Rank Fusion.

Vector search finds chunks by meaning. BM25 finds chunks by exact words.
RRF merges the two ranked lists using rank positions only, because their
raw scores are on different scales and can't be compared directly.
"""

# Our own functions for reading and chunking the syllabus
from chunker import load_text, chunk_by_section

# Our own functions for turning text into vectors
from embedder import embed_chunks, embed_query

# Our two search indexes from Steps 4 and 5
from vector_index import VectorIndex
from bm25_index import BM25Index


class Retriever:
    """Runs vector and keyword search together and merges the results."""

    def __init__(self):
        """Create a retriever with two empty indexes."""
        # Search by meaning
        self.vector_index = VectorIndex()

        # Search by exact words
        self.bm25_index = BM25Index()

    def add_documents(self, chunks):
        """Load the same chunks into both indexes."""
        # Embed the chunks (one Voyage call) and store them in the vector index
        self.vector_index.add_documents(chunks, embed_chunks(chunks))

        # Store the same chunks in the BM25 index (no API call)
        self.bm25_index.add_documents(chunks)

    def search(self, query, k=3, k_rrf=60):
        """Return the k best chunks for the query, merged with RRF.

        Each result is a (chunk, rrf_score) pair, best first.
        k_rrf (usually 60) softens the gap between ranks so no single
        search dominates.
        """
        # Ask each index for more than k results, so good chunks ranked lower by one search can still win
        candidates = k * 5

        # Vector search needs the question as a vector (one Voyage call)
        vector_results = self.vector_index.search(embed_query(query), k=candidates)

        # BM25 search uses the question text directly
        bm25_results = self.bm25_index.search(query, k=candidates)

        # Dictionary of chunk text -> running RRF score
        scores = {}

        # Go through both result lists, one after the other
        for results in (vector_results, bm25_results):
            # enumerate gives each result its rank, starting at 1
            # _ means "ignore this value": we don't use the original score
            for rank, (chunk, _) in enumerate(results, start=1):
                # get(chunk, 0) returns the score so far, or 0 if this chunk is new
                # Add this search's share: higher ranks (smaller numbers) add more
                scores[chunk] = scores.get(chunk, 0) + 1 / (k_rrf + rank)

        # Sort the chunks by their total RRF score, highest first
        ranked = sorted(scores, key=scores.get, reverse=True)

        # Return the top k as (chunk, score) pairs
        return [(chunk, scores[chunk]) for chunk in ranked[:k]]


# Only run this test code when this file is run directly (python retriever.py)
if __name__ == "__main__":
    # Read the syllabus and split it into chunks
    chunks = chunk_by_section(load_text("data/syllabus.md"))

    # Create the retriever and load the chunks into both indexes
    retriever = Retriever()
    retriever.add_documents(chunks)

    # One meaning-based question and one exact-code question
    questions = ["When is the first quiz?", "When is Lab 3.2 due?"]

    # Search each question and print its top 3
    for question in questions:
        print(f"Question: {question}")
        for chunk, score in retriever.search(question, k=3):
            # Show the RRF score to 4 decimal places, then the heading
            print(f"  {score:.4f}  {chunk.splitlines()[0]}")
        # Blank line between questions
        print()