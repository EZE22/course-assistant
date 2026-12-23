"""Course assistant: Claude answers questions and sets reminders using tools.

Claude can call several tools in a row. The loop keeps running tools and
sending results back until Claude gives a final answer.
"""

# The Anthropic client for calling Claude
from anthropic import Anthropic

# Reads ANTHROPIC_API_KEY from the .env file
from dotenv import load_dotenv

# All tool schemas, the name-to-function map, and the saved reminders list
from tools import TOOLS, TOOL_FUNCTIONS, reminders

# Load the keys from .env into the environment
load_dotenv()

# One client for all Claude calls
client = Anthropic()

# The Claude model to use, kept in one place so it is easy to change
MODEL = "claude-sonnet-5-5"


def text_from(response):
    """Join the text blocks in a Claude response into one string."""
    # Content is a list of blocks; keep only the text ones
    return "".join(block.text for block in response.content if block.type == "text")


def run_tool(name, tool_input):
    """Look up a tool by name and run it with Claude's input."""
    # Guard against a tool name we don't have
    if name not in TOOL_FUNCTIONS:
        raise ValueError(f"Unknown tool: {name}")

    # Find the function by name, then unpack the input dict into its arguments
    return TOOL_FUNCTIONS[name](**tool_input)


def run_tools(response):
    """Run every tool Claude asked for and return a list of tool_result blocks."""
    # One tool_result per tool_use block
    results = []

    # Claude can ask for more than one tool in a single reply
    for block in response.content:
        # Skip text blocks; we only care about tool requests
        if block.type != "tool_use":
            continue

        # Show which tool Claude chose and with what input
        print(f"  [tool] {block.name} {block.input}")

        try:
            # Run the tool and get its output
            output = run_tool(block.name, block.input)

            # Success: send the output back as a string, linked by id
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": str(output),
                "is_error": False,
            })
        except Exception as error:
            # Failure: send the error message back so Claude can try again
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": f"Error: {error}",
                "is_error": True,
            })

    # Send all results back together
    return results


def ask(question, max_turns=10):
    """Answer a question, running tools as many times as Claude needs."""
    # The conversation so far: just the user's question
    history = [{"role": "user", "content": question}]

    # Loop at most max_turns times so a confused model can't loop forever
    # _ means we don't need the turn number itself
    for _ in range(max_turns):
        # Call Claude with the full history and every tool (tools are sent every call)
        response = client.messages.create(
            model=MODEL,
            max_tokens=1000,
            tools=TOOLS,
            messages=history,
        )

        # Save Claude's whole reply, including any tool_use blocks
        history.append({"role": "assistant", "content": response.content})

        # No tool requested means Claude is done, so return its answer
        if response.stop_reason != "tool_use":
            return text_from(response)

        # Run the requested tools and send the results back in a USER message
        history.append({"role": "user", "content": run_tools(response)})

    # If we get here, Claude used every turn without finishing
    raise RuntimeError(f"No final answer after {max_turns} turns")


# Only run this test code when this file is run directly (python assistant.py)
if __name__ == "__main__":
    # A request that needs three tools in a row
    question = "Remind me to study 2 days before Quiz 1, at 6 PM."
    print(f"You: {question}")
    print(f"Claude: {ask(question)}")

    # Show what was actually saved
    print(f"\nSaved reminders: {reminders}")