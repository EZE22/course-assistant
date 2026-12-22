"""Split the course syllabus into chunks, one per ## section."""


def load_text(path):
    """Read a text file and return its contents as one string."""
    with open(path, encoding="utf-8") as file:
        return file.read()


def chunk_by_section(text):
    """Split markdown text into chunks at each '## ' heading."""
    # Cut the text wherever a new line starts with "## "
    sections = text.split("\n## ")

    chunks = []
    for section in sections:
        section = section.strip()
        # Skip empty pieces and the "# Title" line at the top
        if not section or section.startswith("# "):
            continue
        # split() removed the "## ", so put it back
        chunks.append("## " + section)
    return chunks


if __name__ == "__main__":
    text = load_text("data/syllabus.md")
    chunks = chunk_by_section(text)
    print(f"Found {len(chunks)} chunks\n")
    for number, chunk in enumerate(chunks, start=1):
        print(f"--- Chunk {number} ---")
        print(chunk[:80])