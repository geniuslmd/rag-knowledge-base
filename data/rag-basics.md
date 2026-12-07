# What Is RAG?

Retrieval-Augmented Generation (RAG) is a pattern for answering questions
with a language model while grounding the answer in an external document
collection. Instead of relying only on what the model memorized during
training, a RAG system first retrieves relevant passages from the
collection and then conditions the answer on those passages.

## The Three Stages

A RAG pipeline has three stages: indexing, retrieval, and generation.

During **indexing**, documents are loaded, split into chunks, converted
into embedding vectors, and stored in a vector index. Chunking matters
because retrieval works at chunk granularity: chunks that are too large
bury the relevant sentence in noise, while chunks that are too small lose
the surrounding context. A chunk size around 500 characters with a small
overlap is a common starting point.

During **retrieval**, the user's question is embedded with the same model
and compared against the stored vectors. The top-k most similar chunks —
often ranked by cosine similarity — become the candidate evidence.

During **generation**, the retrieved chunks are placed into the prompt as
context, and the model writes an answer that should cite them. If the
system skips the model and simply shows the retrieved passages, that is
called an extractive answer; it is less fluent but can never hallucinate
beyond what the sources say.

## Evaluating a RAG System

Retrieval quality is usually measured separately from answer quality.
Two standard retrieval metrics are Recall@k — the fraction of relevant
documents that appear in the top-k results — and MRR (Mean Reciprocal
Rank), which rewards systems that put the first relevant document near
the top. Answer quality is judged by faithfulness (does the answer stick
to the retrieved evidence?) and relevance (does it actually address the
question?).

## Common Failure Modes

Most RAG failures are retrieval failures, not generation failures: the
right chunk was never indexed, the chunking split an answer across two
chunks, or the embedding model could not match the question's wording to
the passage's wording. Debugging a RAG system therefore starts by
inspecting what was retrieved, not by tweaking the prompt.
