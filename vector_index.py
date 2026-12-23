"""Store chunk vectors and find the ones closest to a question.

This is semantic search: it matches by meaning, not exact words.
It compares the question vector against every chunk vector (brute force),
which is fine for a small document like our syllabus.
"""

# Python's built-in math library; we use math.sqrt for square roots
import math

# Our own functions for reading and chunking the syllabus
from chunker import load_text, chunk_by_section

# Our own functions for turning text into vectors
# Importing embedder also runs load_dotenv(), so the Voyage key is loaded
from embedder import embed_chunks, embed_query


def cosine_similarity(a, b):
    """Return how similar two vectors are, from -1 to 1 (higher is closer).

    It measures the direction two vectors point, not their size.
    Same direction means similar meaning.
    """
    # Dot product: pair up numbers by position with zip, multiply each pair, add them all
    # A large total means the vectors point the same way
    dot = sum(x * y for x, y in zip(a, b))

    # Length of vector a: square each number, add them, take the square root
    length_a = math.sqrt(sum(x * x for x in a))

    # Length of vector b, the same way
    length_b = math.sqrt(sum(y * y for y in b))

    # Divide by both lengths to remove size and keep only direction
    # This keeps the result between -1 and 1
    return dot / (length_a * length_b)


class VectorIndex:
    """Holds chunks with their vectors and searches them by meaning."""

    def __init__(self):
        """Create an empty index (runs when you write VectorIndex())."""
        # List of chunk texts
        self.chunks = []

        # List of vectors; vectors[i] belongs to chunks[i]
        self.vectors = []

    def add_documents(self, chunks, vectors):
        """Store chunks and their matching vectors."""
        # extend adds every item from the list (append would add the list as one item)
        self.chunks.extend(chunks)

        # Add vectors the same way so positions stay matched with chunks
        self.vectors.extend(vectors)

    def search(self, query_vector, k=3):
        """Return the k chunks most similar to the query, best first.

        Each result is a (chunk, score) pair. k defaults to 3.
        """
        # Will hold one (chunk, score) pair for every chunk
        scored = []

        # Walk the chunks and vectors together, one matching pair per pass
        for chunk, vector in zip(self.chunks, self.vectors):
            # How close this chunk is to the question
            score = cosine_similarity(query_vector, vector)

            # Save the chunk with its score as a tuple (a fixed pair of values)
            scored.append((chunk, score))

        # Sort by score, highest first
        # lambda pair: pair[1] is a tiny function that returns the score from each pair
        scored.sort(key=lambda pair: pair[1], reverse=True)

        # Return only the top k pairs
        return scored[:k]


# Only run this test code when this file is run directly (python vector_index.py)
# It is skipped when another file imports VectorIndex
if __name__ == "__main__":
    # Read the syllabus and split it into chunks (inner call runs first)
    chunks = chunk_by_section(load_text("data/syllabus.md"))

    # Create an empty index
    index = VectorIndex()

    # Embed the chunks (one Voyage call) and store them with their vectors
    index.add_documents(chunks, embed_chunks(chunks))

    # The test question
    question = "When is the first quiz?"

    # Embed the question (a second Voyage call), then get the top 3 matches
    results = index.search(embed_query(question), k=3)

    # Print the question with a blank line after it
    print(f"Question: {question}\n")

    # Unpack each (chunk, score) pair
    for chunk, score in results:
        # The first line of each chunk is its ## heading
        heading = chunk.splitlines()[0]

        # Show the score to 3 decimal places, then the heading
        print(f"{score:.3f}  {heading}")