import time
import ast
import random
import requests
import json
from typing import Dict, Any, List, Optional, Union
from bson import ObjectId
from pymongo.errors import PyMongoError
from qdrant_client import models
from qdrant_client.models import Filter, FieldCondition, MatchValue
from qdrant_client.http.models import NamedVector, SearchRequest

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from config import Config
from logger import log
from llm_utils import LLM_UTILS
from repositories import repo

workspace_keys_col = repo.collection("workspaceskeys")
subscription_col = repo.collection("subscriptions")
call_col = repo.collection("calls")
transcript_col = repo.collection("calltranscripts")
agent_domains_col = repo.collection("agentdomains")
agents_col = repo.collection("storeagents")
products_col = repo.collection("shopifyproducts")
user_facts_col = repo.collection("user_facts")

def get_store_id_from_agent(agent_id: str) -> Optional[str]:
    if not agent_id:
        return None
    try:
        agent_doc = agents_col.find_one({"agent_id": agent_id}, {"store_id": 1, "_id": 0})
    except PyMongoError as e:
        log.error("DB error fetching store_id for agent_id=%s: %s", agent_id, e)
        return None
    if not agent_doc:
        return None
    store_id = agent_doc.get("store_id")
    return str(store_id) if store_id else None


def get_store_credentials(store_id: str) -> Optional[dict]:
    if not store_id:
        return None
    try:
        store_doc = agents_col.find_one(
            {"store_id": ObjectId(store_id)},
            {"metadata.access_token": 1, "metadata.domain": 1},
        )
    except PyMongoError as e:
        log.error("DB error fetching credentials for store_id=%s: %s", store_id, e)
        return None
    if not store_doc:
        return None
    metadata = store_doc.get("metadata", {})
    token = metadata.get("access_token")
    domain = metadata.get("domain")
    if not token or not domain:
        return None
    return {"access_token": token, "shop_domain": domain}


def get_agent_domains(agent_id: str) -> Optional[Dict[str, Any]]:
    result = agent_domains_col.find_one({"agents.agent_id": agent_id}, {"_id": 0, "agents.$": 1})
    if not result:
        return None
    agent_info = result["agents"][0]
    return {
        "agent_id": agent_info["agent_id"],
        "shopify_domains": [d["domain"] for d in agent_info.get("shopify_domains", [])],
        "woocommerce_domains": [d["domain"] for d in agent_info.get("woocommerce_domains", [])],
    }


def save_message(role: str, text: Any, chat_id: str) -> None:
    transcript_col.insert_one(
        {
            "role": role,
            "text": text,
            "call_id": ObjectId(chat_id),
            "created_at": time.time(),
        }
    )


def _hybrid_search(
    query_text: str, store_id: Optional[str] = None, top_k: int = 5
) -> List[Dict]:
    log.info(f"Hybrid search: '{query_text}', store_id:{store_id}")
    dense_vector = LLM_UTILS.get_embeddings().embed_query(query_text)
    query_filter = (
        Filter(must=[FieldCondition(key="store_id", match=MatchValue(value=store_id))])
        if store_id
        else None
    )
    request = SearchRequest(
        vector=NamedVector(name="dense", vector=dense_vector),
        limit=top_k,
        with_payload=True,
        filter=query_filter,
    )
    results = LLM_UTILS.get_qdrant().search_batch(
        collection_name=Config.PRODUCT_QDRANT_COLLECTION, requests=[request]
    )
    payloads = [point.payload for batch in results for point in batch]
    return payloads


@tool
def knowledge_retriever(query: str, config: RunnableConfig = None) -> List[Dict]:
    """Retrieve knowledge base entries relevant to a query,
    Returns the most relevant entries."""
    try:
        agent_id = config["configurable"].get("agent_id") if config else None
        knowledge_ids = repo.get_agent_knowledge_base_ids(agent_id)
        if not knowledge_ids:
            return [{"text": "No knowledge base IDs found.", "distance": 0}]

        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="knowledge_base_id", match=models.MatchAny(any=knowledge_ids)
                )
            ]
        )
        q_vec = LLM_UTILS.get_embeddings().embed_query(query)
        results = LLM_UTILS.get_qdrant().search(
            collection_name=Config.QDRANT_COLLECTION,
            query_vector=q_vec,
            query_filter=query_filter,
            limit=2,
            with_payload=["window"],
        )
        return [
            {"text": hit.payload.get("window", ""), "distance": hit.score}
            for hit in results
        ]
    except Exception as e:
        log.error(f"Retrieval failed: {e}", exc_info=True)
        return [{"text": f"❌ retrieval failed: {str(e)}", "distance": 0}]


def get_customer_id_by_email(email: str, store_id: str) -> str:
    if not email or not store_id:
        return "email or store_id are not configured yet"
    creds = get_store_credentials(store_id)
    if not creds:
        return "store credentials not found"
    try:
        resp = requests.post(
            f"https://{creds['shop_domain']}/admin/api/2025-07/graphql.json",
            headers={
                "Content-Type": "application/json",
                "X-Shopify-Access-Token": creds["access_token"],
            },
            data=json.dumps(
                {
                    "query": """query GetCustomerByEmail($email: String!) {
                        customers(first: 1, query: $email) {
                            edges {
                            node { id email firstName lastName }
                            }
                        }
                        }""",
                    "variables": {"email": email},
                }
            ),
        )
        resp.raise_for_status()
        edges = resp.json().get("data", {}).get("customers", {}).get("edges", [])
        return edges[0]["node"]["id"] if edges else "no customer_id found"
    except Exception as e:
        return f"error: {e}"


def _query_products(
    flt: Optional[Union[Dict, str]] = None,
    limit: int = 10,
    sort: Optional[Union[Dict[str, int], str]] = None,
    config: RunnableConfig = None,
) -> List[Dict]:
    if isinstance(flt, str):
        try:
            flt = ast.literal_eval(flt)
        except Exception as e:
            raise ValueError(f"Invalid filter string: {flt}") from e
    if isinstance(sort, str):
        try:
            sort = ast.literal_eval(sort)
        except Exception as e:
            raise ValueError(f"Invalid sort string: {sort}") from e

    store_id = config["configurable"].get("store_id") if config else None
    base_filter = {"store_id": store_id} if store_id else {}
    if flt:
        base_filter.update(flt)

    cursor = products_col.find(base_filter)
    if sort:
        cursor = cursor.sort(list(sort.items()))
    if limit:
        cursor = cursor.limit(limit)
    return list(cursor)


def _search_shop_catalog(query: str, store_id: Optional[str] = None) -> List[Dict]:
    handles = _hybrid_search(query, store_id)
    return [
        repo.get_product_by_id(h.get("product_idx"))
        for h in handles
        if h.get("product_idx")
    ]


def _products_to_string(products: List[Dict]) -> str:
    return (
        "\n\n".join(
            f"Product {i}:\n  title: {p.get('title')}\n  options: {p.get('options')}\n  price: {p.get('price')}\n  product_id: {p.get('product_id')}"
            for i, p in enumerate(products, 1)
        )
        or "No products found."
    )


def _retrieval(query: str, config: RunnableConfig = None) -> str:
    store_id = config["configurable"].get("store_id") if config else None
    if not store_id:
        return "No store added. Please configure a store before searching."
    products = _search_shop_catalog(query, store_id)
    return _products_to_string(products)


def _fetch_products_by_ids(product_ids: List[str]) -> List[Dict]:
    if product_ids:
        return [repo.get_response_product_by_id(pid) for pid in product_ids]
    return []


def normalize_ai_content(ai_response):
    if isinstance(ai_response, str):
        return ai_response
    if isinstance(ai_response, dict):
        answer = ai_response.get("chatresponseanswer")
        products = ai_response.get("shopifyRecommendation", {}).get("products") or []
        human_agent = ai_response.get("humanAgent", [])

        product_list = ", ".join(
            f"{p['title']} (ID: {p['product_id']})"
            for p in products
            if p.get("product_id") and p.get("title")
        )
        if answer and product_list:
            ai_text = f"{answer} Recommended products: {product_list}."
        elif answer:
            ai_text = answer
        elif product_list:
            ai_text = f"Recommended products: {product_list}."
        else:
            ai_text = "No recommendations available."

        if human_agent:
            ai_text += f" (Human agent suggestions: {', '.join(map(str, human_agent))})"
        return ai_text
    if isinstance(ai_response, list):
        return " ".join(str(item) for item in ai_response)
    return str(ai_response)


def get_chat_history(chat_id: str, limit: int = 7) -> List[Dict]:
    cursor = transcript_col.find({"call_id": ObjectId(chat_id)}).sort("_id", -1).limit(limit)
    history = [
        {"role": m.get("role"), "content": normalize_ai_content(m.get("text"))}
        for m in cursor
    ]
    return list(reversed(history))


def _get_product_samples(store_id, sample: int = 10, example_count: int = 2) -> List[Dict]:
    docs_cursor = products_col.find({"store_id": store_id}).limit(sample)
    docs = list(docs_cursor)
    if len(docs) <= example_count:
        examples = docs
    else:
        examples = random.sample(docs, example_count)
    return examples


def _get_products(store_id, sample: int = 100, example_count: int = 12) -> List[Dict]:
    docs_cursor = products_col.find({"store_id": store_id}, {"title": 1, "_id": 0}).limit(sample)
    docs = list(docs_cursor)
    if len(docs) <= example_count:
        examples = docs
    else:
        examples = random.sample(docs, example_count)
    return examples
