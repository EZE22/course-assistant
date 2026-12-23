"""Ask Claude a course question and let it call the search tool once.

This is a single round trip. Step 8 turns it into a full tool loop.
"""

# The Anthropic client for calling Claude
from anthropic import Anthropic

# Reads ANTHROPIC_API_KEY from the .env file
from dotenv import load_dotenv

# Our tool function and its schema from Block 1
from tools import search_course_content, search_course_content_schema

# Load the keys from .env into the environment
load_dotenv()

# One client for all Claude calls; it finds ANTHROPIC_API_KEY automatically
client = Anthropic()

# The Claude model to use, kept in one place so it is easy to change
MODEL = "claude-sonnet-5-5"


def text_from(response):
    """Join the text blocks in a Claude response into one string."""
    # Content is a list of blocks; keep only the text ones (never assume content[0])
    return "".join(block.text for block in response.content if block.type == "text")


def ask(question):
    """Send a question to Claude, run one search if it asks, and return the answer."""
    # The conversation so far: just the user's question
    history = [{"role": "user", "content": question}]

    # Call 1: send the question and tell Claude the tool exists
    response = client.messages.create(
        model=MODEL,
        max_tokens=1000,
        tools=[search_course_content_schema],
        messages=history,
    )

    # If Claude did not ask for a tool, its reply is already the answer
    if response.stop_reason != "tool_use":
        return text_from(response)

    # Save Claude's whole reply (including the tool_use block) to the history
    history.append({"role": "assistant", "content": response.content})

    # Find the tool_use block among the content blocks
    tool_use = next(block for block in response.content if block.type == "tool_use")

    # Show which query Claude chose, so we can see its decision
    print(f"[Claude searched for: {tool_use.input['query']}]")

    # Run our function with Claude's input; ** unpacks {"query": "..."} into query="..."
    result = search_course_content(**tool_use.input)

    # Send the result back in a USER message, linked to the request by its id
    history.append({
        "role": "user",
        "content": [{
            "type": "tool_result",
            "tool_use_id": tool_use.id,
            "content": result,
        }],
    })

    # Call 2: send the full history (tools must be sent every call)
    response = client.messages.create(
        model=MODEL,
        max_tokens=1000,
        tools=[search_course_content_schema],
        messages=history,
    )

    # This reply is Claude's answer, written from the search results
    return text_from(response)


# Only run this test code when this file is run directly (python assistant.py)
if __name__ == "__main__":
    # One course question (should search) and one greeting (should not)
    for question in ["When is Lab 3.2 due?", "Hi there!"]:
        print(f"\nYou: {question}")
        print(f"Claude: {ask(question)}")