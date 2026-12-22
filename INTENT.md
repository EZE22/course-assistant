# Intent

## What
A command line course assistant that answers questions about a course syllabus and sets reminders for course dates, built with the Claude API.

## Why
To practice two core patterns for LLM applications in one project: retrieval augmented generation (RAG) and tool use. Claude decides when to search the syllabus and when to call a reminder tool, which makes this agentic RAG.

## What it should do
- Answer questions using only the syllabus, and say so when the answer is not there
- Find relevant content with hybrid search: embeddings (VoyageAI) plus keyword search (BM25), merged with Reciprocal Rank Fusion
- Expose search as a tool Claude calls, not a step that runs on every question
- Set reminders for course events using date and time tools

## Out of scope
- No web or chat UI (command line only)
- One syllabus document, not a library of documents
- Reminders are not saved after the program ends
- The syllabus is fictional sample data, not real course content