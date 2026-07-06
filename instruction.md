Build the retrieval workflow as an **iterative agentic retrieval graph** instead of a single retrieval tool call.

### Goal

The agent should **not** retrieve documents once and immediately answer. Instead, it should iteratively search, evaluate retrieval quality, refine the search strategy, and only answer when it has sufficient evidence.

---

## Architecture

Implement the retrieval pipeline as a LangGraph state machine.

Suggested flow:

```text
START
   │
   ▼
Agent
   │
   ▼
Retrieve Documents
   │
   ▼
Rerank Documents
   │
   ▼
Evaluate Retrieval Quality
   │
   ├── Good Evidence ───────────────► Generate Answer
   │
   ├── Rewrite Query ───────────────► Retrieve Again
   │
   ├── Apply Metadata Filters ──────► Retrieve Again
   │
   ├── Expand Around Good Chunks ───► Retrieve Again
   │
   └── Max Iterations ──────────────► Return "Insufficient Evidence"
```

Do **not** implement retrieval as a single black-box tool.

---

## State

Extend the LangGraph state to include fields such as:

* original_query
* rewritten_query
* retrieved_documents
* reranked_documents
* relevant_documents
* applied_filters
* retrieval_history
* iteration_count
* retrieval_score
* evidence_sufficient (bool)
* final_answer

Persist retrieval history so each iteration can inspect previous attempts.

---

## Retrieval

Implement hybrid retrieval.

Support:

* Dense vector search (Qdrant)
* Metadata filtering
* Adjustable top_k
* Optional keyword/BM25 retrieval (if available)

Return a larger candidate set (e.g., 30–50 documents), not only the top 5.

---

## Reranking

After retrieval:

* Rerank using a CrossEncoder (or existing reranker if available).
* Keep only the highest-quality documents.
* Store reranker scores.

The LLM should never receive raw retrieval results without reranking.

---

## Retrieval Evaluation

Create a node whose responsibility is determining whether the retrieved evidence is sufficient.

The evaluator should consider:

* Number of relevant chunks
* Reranker confidence
* Metadata consistency
* Diversity of evidence
* Duplicate chunks
* Whether the retrieved content actually answers the user's question

Return structured output such as:

```python
{
    "status": "good" | "rewrite" | "filter" | "expand" | "fail",
    "reason": "...",
    "confidence": 0.0-1.0
}
```

Avoid free-form parsing.

---

## Query Rewriting

When retrieval quality is poor:

Generate one or more improved search queries.

Examples:

Original:

"Can I carry over PTO?"

Rewrite into:

* leave carry forward
* annual leave carryover
* unused leave policy
* PTO carryover rules

Run retrieval again using rewritten queries.

---

## Metadata Filtering

Allow the agent to narrow retrieval using Qdrant metadata.

Examples:

* department = HR
* country = India
* year = 2025
* document_type = policy

Do not allow arbitrary filters.

Maintain an allow-list of supported metadata fields.

Validate every filter before querying Qdrant.

---

## Neighbor Expansion

If one retrieved chunk has a very high reranker score:

Retrieve neighboring chunks or the parent document.

This helps preserve context instead of answering from isolated chunks.

---

## Looping

The graph should support multiple retrieval iterations.

Pseudo logic:

```
Retrieve

↓

Rerank

↓

Evaluate

↓

Good?
    Yes → Answer

No

↓

Rewrite OR Filter OR Expand

↓

Retrieve Again
```

Stop conditions:

* sufficient evidence found
* maximum iterations reached (default 3–5)
* no improvement between iterations
* repeated retrieval of the same documents

---

## Tool Design

Do not expose one monolithic retrieval tool.

Instead expose modular tools/functions such as:

* retrieve_documents()
* rerank_documents()
* rewrite_query()
* apply_metadata_filters()
* expand_neighbor_chunks()
* evaluate_retrieval()
* generate_answer()

Each should have a single responsibility.

---

## Agent Responsibilities

The LLM should make high-level decisions only.

Examples:

* Retrieval quality is poor.
* Search should be narrowed to HR policies.
* Rewrite the query.
* More evidence is required.

The LLM should **not** directly construct Qdrant payloads or arbitrary filter expressions.

Deterministic Python code should perform:

* Qdrant filter construction
* Metadata validation
* Threshold checks
* Deduplication
* Reranking
* Loop termination

---

## Logging

Log every retrieval iteration:

* iteration number
* search query
* filters used
* retrieved document IDs
* reranker scores
* evaluation decision
* next action

This should make retrieval fully observable and debuggable.

---

## Code Quality

* Follow clean architecture.
* Keep graph nodes modular.
* Separate business logic from LangGraph orchestration.
* Strong typing throughout.
* Async where appropriate.
* Easy to extend with additional retrieval strategies.

The final result should be a production-ready agentic retrieval workflow where retrieval is iterative, measurable, and controlled rather than a one-shot vector search.
