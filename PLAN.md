# Plan

Each step is built on its own branch and merged with a pull request.

## Setup

- [x] Create repo, virtual environment, and install dependencies
- [x] Add API keys to .env (ignored by git)
- [x] Write INTENT.md and PLAN.md

## Build steps

- [x] 1. Syllabus: add a fictional course syllabus in markdown (feature/syllabus)
- [x] 2. Chunking: split the syllabus into chunks by section (feature/chunking)
- [x] 3. Embeddings: turn chunks into vectors with VoyageAI (feature/embeddings)
- [x] 4. Vector index: store vectors and search by cosine similarity (feature/vector-index)
- [x] 5. BM25 index: add keyword search over the same chunks (feature/bm25)
- [x] 6. Retriever: combine both indexes with Reciprocal Rank Fusion (feature/retriever)
- [x] 7. Search tool: expose the retriever as a search_course_content tool (feature/search-tool)
- [x] 8. Reminder tools: add date, duration, and reminder tools with a tool loop (feature/reminder-tools)
- [x] 9. Grounded answers: system prompt that answers only from the syllabus (feature/grounding)

## Later

- [ ] README with setup steps and example questions
- [ ] .env.example with placeholder keys