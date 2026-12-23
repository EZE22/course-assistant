"""Split the course syllabus into chunks, one per ## section.

Each chunk is one section of the syllabus with its heading kept at the top,
so later steps can embed and search each section on its own.
"""


def load_text(path):
    """Read a text file and return its contents as one string."""
    # Open the file at 'path' for reading; utf-8 avoids Windows encoding errors
    # 'with' closes the file automatically when this block ends
    with open(path, encoding="utf-8") as file:
        # Read the whole file into one string and send it back to the caller
        return file.read()


def chunk_by_section(text):
    """Split markdown text into chunks at each '## ' heading.

    Returns a list of strings. Each string starts with its '## ' heading.
    The '# Title' line at the top of the document is dropped.
    """
    # Cut the text into a list wherever a new line starts with "## "
    # split() removes the "\n## " it cuts on, so headings lose their "## "
    sections = text.split("\n## ")

    # Empty list that will hold the finished chunks
    chunks = []

    # Go through each piece of text from the split, one at a time
    for section in sections:
        # Remove spaces and blank lines from the start and end of the piece
        section = section.strip()

        # Skip this piece if it is empty, or if it is the "# Title" line
        if not section or section.startswith("# "):
            # Jump to the next piece without running the lines below
            continue

        # Put the "## " back on the heading and add the chunk to the list
        chunks.append("## " + section)

    # After the loop finishes, send the full list of chunks back
    return chunks


# Only run this test code when this file is run directly (python chunker.py)
# It is skipped when another file imports these functions
if __name__ == "__main__":
    # Read the syllabus file into one string
    text = load_text("data/syllabus.md")

    # Split the string into a list of section chunks
    chunks = chunk_by_section(text)

    # Show how many chunks were made; \n adds a blank line after
    print(f"Found {len(chunks)} chunks\n")

    # Loop over the chunks, numbering them from 1 instead of 0
    for number, chunk in enumerate(chunks, start=1):
        # Print a label for this chunk
        print(f"--- Chunk {number} ---")
        # Print only the first 80 characters so the output stays short
        print(chunk[:80])