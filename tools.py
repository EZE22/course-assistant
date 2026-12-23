"""Tools that Claude can call.

Each tool has two parts:
  1. A Python function that does the work.
  2. A schema that tells Claude what the tool does and what input to send.
"""

# Python's built-in date and time tools
from datetime import datetime, timedelta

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


# Reminders are kept in memory only; they disappear when the program ends
reminders = []

# The time units Claude is allowed to use with add_duration_to_datetime
ALLOWED_UNITS = ["minutes", "hours", "days", "weeks"]


def get_current_datetime():
    """Return the current local date and time as a string."""
    # now() gets the current date and time; strftime formats it as text
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def add_duration_to_datetime(datetime_str, duration, unit="days"):
    """Add (or subtract, with a negative duration) time to a date.

    datetime_str must look like 2027-02-23 or 2027-02-23 18:00.
    """
    # Reject units we don't support, with a clear error Claude can fix
    if unit not in ALLOWED_UNITS:
        raise ValueError(f"unit must be one of {ALLOWED_UNITS}")

    # fromisoformat turns text like "2027-02-23" into a datetime object
    start = datetime.fromisoformat(datetime_str)

    # Build a time span; ** turns {"days": -2} into timedelta(days=-2)
    span = timedelta(**{unit: duration})

    # Add the span to the start date and format the result as text
    return (start + span).strftime("%Y-%m-%d %H:%M")


def set_reminder(content, timestamp):
    """Save a reminder and return a confirmation message."""
    # Check the timestamp is a real date; this raises an error if it is not
    when = datetime.fromisoformat(timestamp)

    # Store the reminder as a small dictionary
    reminders.append({"content": content, "timestamp": when.strftime("%Y-%m-%d %H:%M")})

    # Tell Claude what was saved so it can confirm to the user
    return f"Reminder set: '{content}' at {when.strftime('%Y-%m-%d %H:%M')}"


# Schema for get_current_datetime: no inputs needed
get_current_datetime_schema = ToolParam({
    "name": "get_current_datetime",
    "description": (
        "Get the current local date and time as 'YYYY-MM-DD HH:MM'. Use this when "
        "the user mentions today, now, or a relative time like 'in 3 days'."
    ),
    # An empty properties object means the tool takes no input
    "input_schema": {"type": "object", "properties": {}},
})

# Schema for add_duration_to_datetime: a date, an amount, and a unit
add_duration_to_datetime_schema = ToolParam({
    "name": "add_duration_to_datetime",
    "description": (
        "Add or subtract time from a date. Use a negative duration to go back in time, "
        "for example -2 days for '2 days before'. Returns 'YYYY-MM-DD HH:MM'."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            # The starting date, in a format fromisoformat can read
            "datetime_str": {
                "type": "string",
                "description": "Start date as 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM'.",
            },
            # How much time to add; negative numbers subtract
            "duration": {
                "type": "integer",
                "description": "Amount of time to add. Negative to subtract.",
            },
            # enum limits Claude to these exact values
            "unit": {
                "type": "string",
                "enum": ALLOWED_UNITS,
                "description": "The unit of the duration.",
            },
        },
        "required": ["datetime_str", "duration", "unit"],
    },
})

# Schema for set_reminder: what to remember and when
set_reminder_schema = ToolParam({
    "name": "set_reminder",
    "description": (
        "Save a reminder for the user at a specific date and time. Work out the exact "
        "timestamp first (use the other tools if needed), then call this."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            # The reminder text
            "content": {
                "type": "string",
                "description": "What to remind the user about.",
            },
            # When the reminder is for
            "timestamp": {
                "type": "string",
                "description": "When to remind, as 'YYYY-MM-DD HH:MM'.",
            },
        },
        "required": ["content", "timestamp"],
    },
})

# Every schema in one list; this is what we send to Claude on each call
TOOLS = [
    search_course_content_schema,
    get_current_datetime_schema,
    add_duration_to_datetime_schema,
    set_reminder_schema,
]

# Map each tool name to its Python function, so the loop can look it up by name
TOOL_FUNCTIONS = {
    "search_course_content": search_course_content,
    "get_current_datetime": get_current_datetime,
    "add_duration_to_datetime": add_duration_to_datetime,
    "set_reminder": set_reminder,
}

# Only run this test code when this file is run directly (python tools.py)
if __name__ == "__main__":
    # Current date and time on this machine
    print(get_current_datetime())

    # Two days before Quiz 1 (a negative duration subtracts)
    print(add_duration_to_datetime("2027-02-23", -2, "days"))

    # Save a reminder, then show the list
    print(set_reminder("Study for Quiz 1", "2027-02-21 18:00"))
    print(reminders)

    # Look up a function by name, then call it with ** unpacking, just like the loop will
    print(TOOL_FUNCTIONS["add_duration_to_datetime"](**{"datetime_str": "2027-02-23", "duration": -2, "unit": "days"}))

    # Call the tool function directly, the same way our code will when Claude asks
    # print(search_course_content("When is Lab 3.2 due?"))