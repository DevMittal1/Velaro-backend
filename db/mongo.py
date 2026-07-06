from __future__ import annotations
from typing import Dict, Any, Optional
from pymongo import MongoClient
from bson import ObjectId
from core.logger import log

class MongoRepository:
    def __init__(self, uri: str, db_name: str) -> None:
        self.uri = uri
        self.db_name = db_name
        self._client = None
        self._db = None

    @property
    def db(self):
        if self._db is None:
            self._client = MongoClient(self.uri)
            self._db = self._client[self.db_name]
        return self._db

    def collection(self, collection_name: str):
        return self.db[collection_name]

    def get_document(self, collection_name: str, document_id: str) -> Optional[Dict[str, Any]]:
        col = self.collection(collection_name)
        try:
            _id = ObjectId(document_id)
        except Exception:
            log.error("Invalid ObjectId: %s", document_id)
            return None

        doc = col.find_one({"_id": _id})
        if not doc:
            return None

        return {
            "_id": str(doc["_id"]),
            "knowledge_base_id": str(doc.get("knowledge_base_id", "")),
            "name": doc.get("name"),
            "type": doc.get("type"),
            "content": doc.get("content", ""),
        }

    def get_agent_id_by_call_id(self, collection_name: str, call_id: str) -> Optional[str]:
        col = self.collection(collection_name)
        try:
            call = col.find_one({"call_id": call_id}, {"agent_id": 1})
            if call and "agent_id" in call:
                return str(call["agent_id"])
            return None
        except Exception as e:
            log.error("Error fetching agent_id for call_id %s: %s", call_id, e)
            return None

    def get_agent_knowledge_base_ids(self, agent_id: str) -> list[str]:
        try:
            agent = self.collection("storeagents").find_one(
                {"_id": ObjectId(agent_id)},
                {"knowledge_base_id": 1},
            )
            if not agent:
                return []

            kb = agent.get("knowledge_base_id")
            return (
                [str(k) for k in kb]
                if isinstance(kb, list)
                else [str(kb)] if kb else []
            )
        except Exception as e:
            log.error("Error fetching knowledge_base_id for agent %s: %s", agent_id, e)
            return []

    def get_agent_system_prompt(self, agent_id: str) -> str:
        try:
            agent = self.collection("storeagents").find_one(
                {"_id": ObjectId(agent_id)},
                {"chat_prompt": 1},
            )
            if not agent:
                return ""
            kb = agent.get("chat_prompt")
            if isinstance(kb, list) and kb:
                return str(kb[0])
            elif isinstance(kb, str):
                return kb
            else:
                return ""
        except Exception as e:
            log.error("Error fetching chat_prompt for agent %s: %s", agent_id, e)
            return ""

    def get_product_by_id(self, product_id: str):
        collection = self.collection("shopifyproducts")
        product = collection.find_one({"product_id": product_id}, {"_id": 0})
        if not product:
            return None
        for field in ["__v", "createdAt", "updatedAt", "store_id"]:
            product.pop(field, None)
        return product

    def get_response_product_by_id(self, product_id: str):
        collection = self.collection("shopifyproducts")
        product = collection.find_one({"product_id": product_id}, {"_id": 0})
        if not product:
            return None
        product["currency"] = "INR"
        for field in ["__v", "createdAt", "updatedAt", "store_id", "options", "tags"]:
            product.pop(field, None)
        return product

    def get_all_products(self, store_id: str):
        collection = self.collection("shopifyproducts")
        products = list(collection.find({"store_id": store_id}, {"_id": 0}))
        log.info(f"Total products fetched: {len(products)}")
        return products
