# Course Assistant

A command line course assistant built with the Claude API. It answers questions about a course syllabus and sets reminders for course dates. Claude decides when to search the syllabus and when to use date and reminder tools, which makes this an example of agentic RAG.

The syllabus in `data/syllabus.md` is fictional sample data.

## Features

- **Hybrid search:** combines semantic search (VoyageAI embeddings with cosine similarity) and keyword search (BM25), merged with Reciprocal Rank Fusion
- **Search as a tool:** Claude calls `search_course_content` only when a question needs it
- **Reminder tools:** get the current date, add or subtract time, and save reminders
- **Multi-turn tool loop:** Claude can chain several tools in one request, with a turn limit and error handling
- **Grounded answers:** a system prompt keeps answers to what the syllabus says, and Claude says so when the syllabus does not cover a question

## How it works

1. `chunker.py` splits the syllabus into one chunk per `##` section.
2. `embedder.py` turns chunks and questions into vectors with VoyageAI (`voyage-4`).
3. `vector_index.py` finds chunks by meaning with cosine similarity.
4. `bm25_index.py` finds chunks by exact words with BM25.
5. `retriever.py` runs both searches and merges the rankings with Reciprocal Rank Fusion.
6. `tools.py` defines the tool functions, their schemas, and a name to function map.
7. `assistant.py` runs the tool loop with a grounding system prompt.

## Program flow

```mermaid
flowchart TD
    Q[User question] --> C[Claude with system prompt and tools]
    C -->|tool_use| T{Which tool?}
    C -->|done| A[Final answer]
    T -->|search_course_content| R[Retriever]
    T -->|date and reminder tools| D[Date math and reminders]
    R --> V[Vector search with VoyageAI embeddings]
    R --> B[BM25 keyword search]
    V --> F[Reciprocal Rank Fusion]
    B --> F
    F --> K[Top 3 syllabus sections]
    K -->|tool_result| C
    D -->|tool_result| C
```

The loop runs until Claude stops asking for tools, up to 10 turns.

## Setup

Requires Python 3.12 or later, an Anthropic API key, and a VoyageAI API key.

```
git clone https://github.com/EZE22/course-assistant.git
cd course-assistant
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux, activate the virtual environment with `source .venv/bin/activate`.

Copy `.env.example` to `.env` and add your keys:

```
ANTHROPIC_API_KEY=your-anthropic-key-here
VOYAGE_API_KEY=your-voyage-key-here
```

## Usage

```
python assistant.py
```

This runs three sample questions: one answered by the syllabus, one the syllabus does not cover, and one off topic. Each module can also be run on its own (for example `python retriever.py`) to test that step.

Example output:

```
You: What is the late policy for labs?
  [tool] search_course_content {'query': 'late lab policy'}
Claude: Late labs lose 10% for each day they're late. The syllabus says labs aren't accepted more than 3 days after the deadline.

You: What textbook do we use?
  [tool] search_course_content {'query': 'textbook'}
Claude: The syllabus doesn't say anything about a required textbook. You could ask the instructor in the course forum.
```

## Design choices

- **Why hybrid search:** embeddings match meaning but can blur exact codes like "Lab 3.2". BM25 matches exact words but takes them literally. Combining both covers each method's blind spots.
- **Why rank fusion:** cosine and BM25 scores are on different scales, so the retriever merges by rank position instead of raw score.
- **Why top 3:** returning several chunks gives Claude room to find the answer when the two searches disagree on order.
- **Why search is a tool:** Claude skips the search for greetings and off-topic questions, which saves calls and keeps answers focused.

## Limitations

- One syllabus document only
- Reminders are kept in memory and are lost when the program ends
- Embeddings are rebuilt on every run (no cache)
- No interactive chat loop or UI yet

## Project files

- `INTENT.md`: what the project is for and what is out of scope
- `PLAN.md`: the build steps, each done on its own branch and pull request

## License

MIT
