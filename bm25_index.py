"""Keyword search over syllabus chunks with BM25.

BM25 scores chunks by exact word matches. Rare words (like "3.2")
count more than common words (like "week"), so exact codes and
names are found reliably.
"""

# Python's built-in regular expression library, used to split text into words
import re

# The BM25 algorithm from the rank_bm25 library
from rank_bm25 import BM25Okapi

# Our own functions for reading and chunking the syllabus
from chunker import load_text, chunk_by_section


def tokenize(text):
    """Lowercase text and split it into words, keeping codes like 3.2 together."""
    # lower() makes "Lab" and "lab" match
    # The pattern grabs runs of letters and numbers, and keeps dotted codes like "3.2" as one word
    # findall returns every match as a list of strings
    return re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*", text.lower())


class BM25Index:
    """Holds chunks and searches them by keyword."""

    def __init__(self):
        """Create an empty index."""
        # List of chunk texts
        self.chunks = []

        # The BM25 model; None until documents are added
        self.bm25 = None

    def add_documents(self, chunks):
        """Store chunks and build the BM25 model from their words."""
        # Add the new chunks to the list
        self.chunks.extend(chunks)

        # Turn every chunk into a list of words (a list comprehension: one result per chunk)
        tokenized = [tokenize(chunk) for chunk in self.chunks]

        # Build the BM25 model; it counts how often each word appears in each chunk
        self.bm25 = BM25Okapi(tokenized)

    def search(self, query, k=3):
        """Return the k chunks that best match the query words, best first."""
        # Split the question into words, then get one score per chunk (same order as self.chunks)
        scores = self.bm25.get_scores(tokenize(query))

        # Pair each chunk with its score
        scored = list(zip(self.chunks, scores))

        # Sort by score, highest first
        scored.sort(key=lambda pair: pair[1], reverse=True)

        # Return only the top k pairs
        return scored[:k]


# Only run this test code when this file is run directly (python bm25_index.py)
if __name__ == "__main__":
    # Read the syllabus and split it into chunks
    chunks = chunk_by_section(load_text("data/syllabus.md"))

    # Create an empty index and load the chunks (no API call; BM25 runs locally)
    index = BM25Index()
    index.add_documents(chunks)

    # A question with an exact code in it
    question = "When is Lab 3.2 due?"

    # Show what the tokenizer does to the question
    print(f"Tokens: {tokenize(question)}\n")

    # Get the top 3 matches and print each score with its heading
    for chunk, score in index.search(question, k=3):
        print(f"{score:.3f}  {chunk.splitlines()[0]}")