"""Tools that Claude can call.

Each tool has two parts:
  1. A Python function that does the work.
  2. A schema that tells Claude what the tool does and what input to send.
"""

# Type helper from the Anthropic SDK that describes a tool schema
from anthropic.types import ToolParam

# Our own functions for reading and chunking the syllabus
from chunker import load_text, chunk_by_section

# Our hybrid search from Step 6
from retriever import Retriever

# Build the retriever once, when this file is first imported
# This embeds the chunks a single time instead of on every search
chunks = chunk_by_section(load_text("data/syllabus.md"))
retriever = Retriever()
retriever.add_documents(chunks)


def search_course_content(query):
    """Search the syllabus and return the best matching sections as one string."""
    # Reject empty searches with a clear error Claude can read and fix
    if not query.strip():
        raise ValueError("query cannot be empty")

    # Run hybrid search and get the top 3 (chunk, score) pairs
    results = retriever.search(query, k=3)

    # Keep only the chunk text (ignore scores with _)
    # Join the chunks with a blank line between them, since tool results must be a string
    return "\n\n".join(chunk for chunk, _ in results)


# The schema Claude reads to decide when and how to use the tool
search_course_content_schema = ToolParam({
    # Must match the key we will use to look up the function
    "name": "search_course_content",

    # Tells Claude WHEN to use the tool and what it gets back
    "description": (
        "Search the Applied AI Engineering 101 syllabus. Use this whenever the user "
        "asks about the course: dates, deadlines, labs, quizzes, grading, policies, "
        "the instructor, or topics. Returns the 3 most relevant syllabus sections as "
        "text. Use a short, focused query, such as 'Quiz 1 date' or 'late lab policy'."
    ),

    # Tells Claude HOW to call it: the inputs, their types, and which are required
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What to search for in the syllabus.",
            }
        },
        "required": ["query"],
    },
})


# Only run this test code when this file is run directly (python tools.py)
if __name__ == "__main__":
    # Call the tool function directly, the same way our code will when Claude asks
    print(search_course_content("When is Lab 3.2 due?"))