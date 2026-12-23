"""Turn syllabus chunks and questions into embeddings with VoyageAI.

An embedding is a list of numbers that captures the meaning of a text.
Texts with similar meaning get similar numbers, which makes search by
meaning possible.
"""

# The VoyageAI library, used to call the embedding API
import voyageai

# Function that reads API keys from the .env file
from dotenv import load_dotenv

# Our own functions from chunker.py, used in the test code below
from chunker import load_text, chunk_by_section

# Read .env and put VOYAGE_API_KEY into the environment
# This must run before the client is created, or the key will be missing
load_dotenv()

# Create one client that talks to VoyageAI
# With no key passed in, it finds VOYAGE_API_KEY in the environment
client = voyageai.Client()


def embed_chunks(chunks):
    """Embed a list of document chunks and return a list of vectors.

    The vectors come back in the same order as the chunks, so
    chunks[0] matches vectors[0].
    """
    # Send every chunk to VoyageAI in one request (faster and cheaper than one call each)
    # model: which embedding model to use (questions must use the same one)
    # input_type "document": these are the texts that will be searched
    result = client.embed(chunks, model="voyage-4", input_type="document")

    # result also holds extra info like token usage; return only the vectors
    return result.embeddings


def embed_query(query):
    """Embed one search question and return its vector."""
    # Wrap the single question in a list, because embed() expects a list of texts
    # input_type "query": this is a question that will be compared against documents
    result = client.embed([query], model="voyage-4", input_type="query")

    # We sent a list of one, so we get a list of one vector back
    # [0] takes that single vector out of the list
    return result.embeddings[0]


# Only run this test code when this file is run directly (python embedder.py)
# It is skipped when another file imports these functions
if __name__ == "__main__":
    # Read the syllabus into one string
    text = load_text("data/syllabus.md")

    # Split it into a list of section chunks
    chunks = chunk_by_section(text)

    # Turn every chunk into a vector (one Voyage API call)
    embeddings = embed_chunks(chunks)

    # Should match: one vector per chunk
    print(f"Chunks: {len(chunks)}")
    print(f"Embeddings: {len(embeddings)}")

    # How many numbers are in each vector (voyage-4 gives 1024)
    print(f"Numbers per embedding: {len(embeddings[0])}")

    # Show the first 5 numbers of the first vector, just to see what one looks like
    print(f"First 5 numbers: {embeddings[0][:5]}")

    # Embed a test question (a second Voyage API call)
    query_vector = embed_query("When is the first quiz?")

    # Must be 1024 too, so it can be compared with the chunk vectors
    print(f"Query numbers: {len(query_vector)}")