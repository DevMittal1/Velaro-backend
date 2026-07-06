import uuid
from typing import Dict, Any, List, Literal, Optional
from bson import ObjectId
from qdrant_client.http.models import Filter, FieldCondition, MatchValue

from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

from config import Config
from logger import log
from llm_utils import LLM_UTILS
from repositories import repo
from ChatAgent.chatschemas import (
    RetrievalState,
    ChunkRelevance,
    RerankResult,
    EvaluationResult,
)

# Allowlist of metadata filters
ALLOWED_METADATA_FIELDS = {"department", "country", "year", "document_type"}

def validate_filters(filters: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure only allowed metadata fields are filtered and sanitize types."""
    valid = {}
    for k, v in filters.items():
        if k in ALLOWED_METADATA_FIELDS and v is not None:
            if k == "year":
                try:
                    valid[k] = int(v)
                except ValueError:
                    log.warning(f"Skipping invalid year format: {v}")
            else:
                valid[k] = str(v)
    return valid

# -----------------------------------
# Retrieval Graph Nodes
# -----------------------------------

async def retrieve_node(state: RetrievalState) -> Dict[str, Any]:
    query = state.get("rewritten_query") or state.get("original_query")
    filters = state.get("applied_filters") or {}
    iteration = state.get("iteration_count", 0)

    log.info(f"[Retrieval Iteration {iteration}] Querying Qdrant with: '{query}' | Filters: {filters}")

    must_conditions = []
    sanitized_filters = validate_filters(filters)
    for key, val in sanitized_filters.items():
        must_conditions.append(
            FieldCondition(key=key, match=MatchValue(value=val))
        )

    agent_id = filters.get("agent_id")
    if agent_id:
        must_conditions.append(
            FieldCondition(key="document_id", match=MatchValue(value=agent_id))
        )

    qdrant_filter = Filter(must=must_conditions) if must_conditions else None

    try:
        results = LLM_UTILS.get_qdrant().search(
            collection_name=Config.QDRANT_COLLECTION,
            query_vector=LLM_UTILS.get_embeddings().embed_query(query),
            query_filter=qdrant_filter,
            limit=30,
        )
    except Exception as e:
        log.error(f"Qdrant search failed: {e}")
        results = []

    retrieved = [
        {
            "id": str(hit.id),
            "question": hit.payload.get("question", ""),
            "answer": hit.payload.get("answer", ""),
            "department": hit.payload.get("department"),
            "country": hit.payload.get("country"),
            "year": hit.payload.get("year"),
            "document_type": hit.payload.get("document_type"),
            "document_id": hit.payload.get("document_id"),
        }
        for hit in results
    ]

    log.info(f"Retrieved {len(retrieved)} candidate chunks from Qdrant.")
    return {
        "retrieved_documents": retrieved,
        "iteration_count": iteration + 1
    }

async def rerank_node(state: RetrievalState) -> Dict[str, Any]:
    query = state.get("rewritten_query") or state.get("original_query")
    retrieved = state.get("retrieved_documents") or []

    if not retrieved:
        return {"reranked_documents": [], "relevant_documents": [], "retrieval_score": 0.0}

    structured_model = LLM_UTILS.get_llm().with_structured_output(RerankResult)

    chunks_text = "\n".join(
        [f"ID: {doc['id']} | Q: {doc['question']} | A: {doc['answer']}" for doc in retrieved]
    )

    system_prompt = SystemMessage(
        content=(
            "You are a precision reranker. Evaluate the relevance of each document chunk to the search query.\n"
            "Assign a relevance score from 0.0 (totally irrelevant) to 1.0 (perfectly relevant)."
        )
    )
    user_prompt = HumanMessage(
        content=f"Search Query: {query}\n\nDocument Chunks:\n{chunks_text}"
    )

    try:
        rerank_res = await structured_model.ainvoke([system_prompt, user_prompt])
        scores_map = {item.chunk_id: item.relevance_score for item in rerank_res.scores}
    except Exception as e:
        log.error(f"Reranker invoke failed: {e}. Fallback to 0.5 default.")
        scores_map = {doc["id"]: 0.5 for doc in retrieved}

    reranked = []
    relevant = []
    top_score = 0.0

    for doc in retrieved:
        score = scores_map.get(doc["id"], 0.0)
        doc_scored = {**doc, "score": score}
        reranked.append(doc_scored)
        if score >= 0.6:
            relevant.append(doc_scored)
        top_score = max(top_score, score)

    relevant.sort(key=lambda x: x["score"], reverse=True)
    reranked.sort(key=lambda x: x["score"], reverse=True)

    log.info(f"Reranking completed. Chunks >= 0.6 relevance: {len(relevant)} | Top Score: {top_score:.2f}")

    return {
        "reranked_documents": reranked,
        "relevant_documents": relevant,
        "retrieval_score": top_score
    }

async def evaluate_node(state: RetrievalState) -> Dict[str, Any]:
    query = state.get("original_query")
    relevant = state.get("relevant_documents") or []
    iteration = state.get("iteration_count", 0)

    structured_model = LLM_UTILS.get_llm().with_structured_output(EvaluationResult)

    chunks_text = "\n".join(
        [f"Q: {doc['question']} | A: {doc['answer']}" for doc in relevant[:10]]
    )

    system_prompt = SystemMessage(
        content=(
            "You are a strict data evaluator. Determine if the retrieved document chunks contain sufficient, "
            "factual, and specific evidence to fully answer the user's question without hallucinating.\n"
            "Respond with 'good' if the evidence is sufficient.\n"
            "Respond with 'rewrite' if query needs to be broader or rewritten.\n"
            "Respond with 'filter' if you need to narrow down by year, country, or department.\n"
            "Respond with 'expand' if you see a matching chunk but need the wider context of the parent doc.\n"
            "Respond with 'fail' if the info is completely absent."
        )
    )
    user_prompt = HumanMessage(
        content=f"User Question: {query}\n\nEvidence Chunks:\n{chunks_text}"
    )

    try:
        evaluation = await structured_model.ainvoke([system_prompt, user_prompt])
        status = evaluation.status
        reason = evaluation.reason
        confidence = evaluation.confidence
    except Exception as e:
        log.error(f"Evaluation invoke failed: {e}")
        status = "fail"
        reason = "Evaluator failed"
        confidence = 0.0

    log.info(f"Evaluation outcome: status='{status}' | Confidence={confidence:.2f} | Reason: {reason}")

    history_entry = {
        "iteration": iteration,
        "query": query,
        "status": status,
        "confidence": confidence,
        "reason": reason,
    }
    history = state.get("retrieval_history") or []
    history.append(history_entry)

    evidence_sufficient = (status == "good" and confidence >= 0.7)

    return {
        "evidence_sufficient": evidence_sufficient,
        "retrieval_history": history,
        "applied_filters": {**state.get("applied_filters", {}), "__eval_status__": status}
    }

async def rewrite_node(state: RetrievalState) -> Dict[str, Any]:
    query = state.get("rewritten_query") or state.get("original_query")

    system_prompt = SystemMessage(
        content="You are an expert search engine query rewriter. Formulate a single, optimized search query to retrieve relevant policy documents."
    )
    user_prompt = HumanMessage(
        content=f"Original Query: '{query}'\nGenerate a clean keyword search string."
    )

    try:
        res = await LLM_UTILS.get_llm().ainvoke([system_prompt, user_prompt])
        new_query = str(res.content).strip().replace('"', '')
    except Exception:
        new_query = query

    log.info(f"Rewrote query to: '{new_query}'")
    return {"rewritten_query": new_query}

async def filter_node(state: RetrievalState) -> Dict[str, Any]:
    query = state.get("original_query")
    filters = state.get("applied_filters") or {}

    class ExtractedFilters(BaseModel):
        department: Optional[str] = Field(None, description="HR, Engineering, Sales, Finance etc.")
        country: Optional[str] = Field(None, description="USA, India, Global etc.")
        year: Optional[int] = Field(None, description="2025, 2026 etc.")
        document_type: Optional[str] = Field(None, description="policy, manual, FAQ etc.")

    structured_model = LLM_UTILS.get_llm().with_structured_output(ExtractedFilters)

    system_prompt = SystemMessage(
        content="Extract search filters (department, country, year, document_type) from the user's question. Return null for fields not specified."
    )
    user_prompt = HumanMessage(content=f"Question: {query}")

    try:
        extracted = await structured_model.ainvoke([system_prompt, user_prompt])
        new_filters = {k: v for k, v in extracted.model_dump().items() if v is not None}
    except Exception:
        new_filters = {}

    merged = {**filters, **new_filters}
    valid = validate_filters(merged)
    if "agent_id" in filters:
        valid["agent_id"] = filters["agent_id"]

    log.info(f"Applied validated filters: {valid}")
    return {"applied_filters": valid}

async def expand_node(state: RetrievalState) -> Dict[str, Any]:
    relevant = state.get("relevant_documents") or []
    if not relevant:
        return {}

    top_chunk = relevant[0]
    expanded_docs = []
    try:
        document_col = repo.collection("documents")
        doc = document_col.find_one({"knowledge_base_id": ObjectId(top_chunk.get("document_id"))})
        if not doc:
            doc = document_col.find_one({"_id": ObjectId(top_chunk.get("document_id"))})

        if doc and doc.get("content"):
            log.info(f"Neighbor Expansion successful. Retrieved full parent document content ({len(doc.get('content'))} chars).")
            expanded_docs = [{
                "id": str(doc["_id"]),
                "question": "Full Document Context",
                "answer": doc["content"],
                "score": 1.0
            }]
    except Exception as e:
        log.error(f"Error expanding parent document context: {e}")

    if expanded_docs:
        return {"relevant_documents": expanded_docs}
    return {}

async def answer_node(state: RetrievalState) -> Dict[str, Any]:
    query = state.get("original_query")
    relevant = state.get("relevant_documents") or []

    system_prompt = SystemMessage(
        content=(
            "You are an AI support agent. Answer the user's question accurately using only the provided evidence.\n"
            "Cite relevant sections, years, or departments if available. Be concise and professional."
        )
    )

    evidence = "\n\n".join(
        [f"Source [Score: {doc.get('score', 1.0):.2f}]:\nQ: {doc['question']}\nA: {doc['answer']}" for doc in relevant]
    )

    user_prompt = HumanMessage(
        content=f"User Question: {query}\n\nEvidence:\n{evidence}"
    )

    try:
        res = await LLM_UTILS.get_llm().ainvoke([system_prompt, user_prompt])
        answer = str(res.content)
    except Exception as e:
        log.error(f"Answer generation failed: {e}")
        answer = "I'm sorry, I was unable to generate an answer from the retrieved policy documents."

    return {"final_answer": answer}

async def fail_node(state: RetrievalState) -> Dict[str, Any]:
    log.warning("Retrieval graph resolved with Insufficient Evidence.")
    return {"final_answer": "Insufficient evidence in policy documents to answer this question. Please connect to a human agent."}


# -----------------------------------
# Router Logic & Graph compilation
# -----------------------------------

def evaluate_route(state: RetrievalState) -> Literal["generate_answer", "rewrite", "filter", "expand", "fail"]:
    if state.get("evidence_sufficient", False):
        return "generate_answer"

    status = state.get("applied_filters", {}).get("__eval_status__", "fail")
    iteration = state.get("iteration_count", 0)

    if iteration >= 3:
        log.info(f"Max iterations reached ({iteration}). Routing to fail.")
        return "fail"

    if status == "rewrite":
        return "rewrite"
    elif status == "filter":
        return "filter"
    elif status == "expand":
        return "expand"
    else:
        return "fail"

def build_retrieval_graph():
    workflow = StateGraph(RetrievalState)

    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("rerank", rerank_node)
    workflow.add_node("evaluate", evaluate_node)
    workflow.add_node("rewrite", rewrite_node)
    workflow.add_node("filter", filter_node)
    workflow.add_node("expand", expand_node)
    workflow.add_node("generate_answer", answer_node)
    workflow.add_node("fail", fail_node)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "rerank")
    workflow.add_edge("rerank", "evaluate")

    workflow.add_conditional_edges(
        "evaluate",
        evaluate_route,
        {
            "generate_answer": "generate_answer",
            "rewrite": "rewrite",
            "filter": "filter",
            "expand": "expand",
            "fail": "fail"
        }
    )

    workflow.add_edge("rewrite", "retrieve")
    workflow.add_edge("filter", "retrieve")
    workflow.add_edge("expand", "retrieve")

    workflow.add_edge("generate_answer", END)
    workflow.add_edge("fail", END)

    return workflow.compile(name="IterativeAgenticRetrieval")

iterative_retrieval_graph = build_retrieval_graph()
