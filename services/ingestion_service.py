import uuid
from typing import List, Dict, Tuple, Any, Optional
from bson import ObjectId
from qdrant_client.http.models import PointStruct
from rank_bm25 import BM25Okapi
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from datetime import datetime, timezone

from db import repo
from core.llm import LLM_UTILS
from core.config import Config
from core.logger import log

class QAPair(BaseModel):
    question: str = Field(description="A question derived from the input")
    answer: str = Field(description="Answer to the question")
    department: Optional[str] = Field(None, description="Department this content belongs to (e.g. HR, Engineering, Sales, Support)")
    country: Optional[str] = Field(None, description="Country this content applies to (e.g. India, USA, Global)")
    year: Optional[int] = Field(None, description="Year this content is relevant to (e.g. 2025, 2026)")
    document_type: Optional[str] = Field(None, description="Type of document (e.g. policy, FAQ, manual, instructions)")

class QAList(BaseModel):
    qa_pairs: List[QAPair]

class IngestionService:
    def __init__(self):
        self.document_col = repo.collection("documents")
        self.agent_col = repo.collection("storeagents")
        self.products_col = repo.collection("shopifyproducts")

    def create_knowledge_base(self, name: str, workspace_id: str) -> str:
        try:
            kb_col = repo.collection("knowledgebases")
            res = kb_col.insert_one({
                "name": name,
                "workspace_id": ObjectId(workspace_id),
                "created_at": datetime.now(timezone.utc)
            })
            log.info(f"Knowledge base created: {res.inserted_id}")
            return str(res.inserted_id)
        except Exception as e:
            log.error(f"Failed to create knowledge base: {e}")
            raise RuntimeError(f"Failed to create knowledge base: {e}")

    def create_document(self, knowledge_base_id: str, name: str, doc_type: str, content: str) -> str:
        try:
            res = self.document_col.insert_one({
                "knowledge_base_id": ObjectId(knowledge_base_id),
                "name": name,
                "type": doc_type,
                "content": content
            })
            log.info(f"Document created: {res.inserted_id}")
            return str(res.inserted_id)
        except Exception as e:
            log.error(f"Failed to create document: {e}")
            raise RuntimeError(f"Failed to create document: {e}")

    def create_product(self, store_id: str, product_id: int, title: str, tags: List[str], price: float, options: Optional[str] = None) -> str:
        try:
            res = self.products_col.insert_one({
                "store_id": ObjectId(store_id),
                "product_id": product_id,
                "title": title,
                "tags": tags,
                "price": price,
                "options": options or ""
            })
            log.info(f"Product created in MongoDB: {res.inserted_id}")
            return str(res.inserted_id)
        except Exception as e:
            log.error(f"Failed to create product in DB: {e}")
            raise RuntimeError(f"Failed to create product in DB: {e}")


    # ------------------- Agent Registration -------------------
    def create_agent(
        self,
        name: str,
        store_id: str,
        chat_prompt: Optional[str] = None,
        knowledge_base_id: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        try:
            agent_doc = {
                "name": name,
                "store_id": ObjectId(store_id),
                "chat_prompt": chat_prompt or "",
                "knowledge_base_id": [ObjectId(kb_id) for kb_id in knowledge_base_id] if knowledge_base_id else [],
                "metadata": metadata or {},
            }
            res = self.agent_col.insert_one(agent_doc)
            log.info(f"Agent created successfully: {res.inserted_id}")
            return str(res.inserted_id)
        except Exception as e:
            log.error(f"Failed to create agent: {e}")
            raise RuntimeError(f"Failed to create agent: {e}")

    # ------------------- Store Product Indexing -------------------
    def _build_bm25(self, products: List[Dict]) -> BM25Okapi:
        corpus = [
            (p.get("title", "") + " " + " ".join(p.get("tags", []))) for p in products
        ]
        tokenized = [c.lower().split() for c in corpus]
        return BM25Okapi(tokenized)

    def _encode_product(self, text: str, bm25: BM25Okapi) -> Tuple[List[float], Dict]:
        dense_vector = LLM_UTILS.get_embeddings().embed_query(text)
        scores = bm25.get_scores(text.lower().split())
        indices = [i for i, v in enumerate(scores) if v > 0]
        values = [scores[i] for i in indices]
        if not indices:
            indices = [0]
            values = [0.0]
        return dense_vector, {"indices": indices, "values": values}

    def index_store_products(self, store_id: str) -> int:
        try:
            products = repo.get_all_products(store_id)
            if not products:
                raise ValueError("No products found in MongoDB")

            bm25 = self._build_bm25(products)
            points: List[PointStruct] = []

            for product in products:
                text = product.get("title", "") + " " + " ".join(product.get("tags", []))
                dense, sparse = self._encode_product(text, bm25)

                points.append(
                    PointStruct(
                        id=int(product["product_id"]),
                        vector={"dense": dense, "sparse": sparse},
                        payload={
                            "title": text,
                            "store_id": product["store_id"],
                            "product_idx": product["product_id"],
                        },
                    )
                )

            LLM_UTILS.get_qdrant().upsert(
                collection_name=Config.PRODUCT_QDRANT_COLLECTION,
                points=points,
            )
            return len(points)
        except Exception as e:
            log.error(f"Error indexing store products: {e}", exc_info=True)
            raise RuntimeError(f"Error during store product indexing: {e}")

    def add_single_product(self, product: Dict[str, Any], store_id: str) -> bool:
        try:
            product_id = str(product.get("product_id"))
            title = product.get("title", "")
            tags = product.get("tags", "")

            if not product_id or not title:
                raise ValueError("Missing product_id or title")

            if isinstance(tags, list):
                tags_list = tags
            else:
                tags_list = tags.split(",") if tags else []

            text = title + " " + " ".join(tags_list)
            bm25 = self._build_bm25([{"title": title, "tags": tags_list}])
            dense, sparse = self._encode_product(text, bm25)

            point = PointStruct(
                id=int(product_id),
                vector={"dense": dense, "sparse": sparse},
                payload={
                    "title": text,
                    "store_id": store_id,
                    "product_idx": product_id,
                },
            )

            LLM_UTILS.get_qdrant().upsert(
                collection_name=Config.PRODUCT_QDRANT_COLLECTION,
                points=[point],
            )
            log.info(f"[Qdrant] ✅ Added product {product_id} ({title}) to index.")
            return True
        except Exception as e:
            log.error(f"[Qdrant] ❌ Failed to add product {product.get('product_id')}: {e}")
            return False

    def delete_single_product(self, product_id: int, store_id: str) -> bool:
        try:
            LLM_UTILS.get_qdrant().delete(
                collection_name=Config.PRODUCT_QDRANT_COLLECTION,
                points_selector={
                    "filter": {
                        "must": [{"key": "product_idx", "match": {"value": str(product_id)}}]
                    }
                },
            )
            log.info(f"[Qdrant] 🗑️ Deleted product {product_id} from store {store_id}.")
            return True
        except Exception as e:
            log.error(f"[Qdrant] ❌ Failed to delete product {product_id}: {e}")
            return False

    def delete_agent(self, agent_id: str) -> bool:
        try:
            res = self.agent_col.delete_one({"_id": ObjectId(agent_id)})
            return res.deleted_count > 0
        except Exception as e:
            log.error(f"Failed to delete agent: {e}")
            return False

    def delete_knowledge_base(self, kb_id: str) -> bool:
        try:
            kb_col = repo.collection("knowledgebases")
            kb_col.delete_one({"_id": ObjectId(kb_id)})
            self.document_col.delete_many({"knowledge_base_id": ObjectId(kb_id)})
            return True
        except Exception as e:
            log.error(f"Failed to delete KB: {e}")
            return False

    def delete_document(self, doc_id: str) -> bool:
        try:
            res = self.document_col.delete_one({"_id": ObjectId(doc_id)})
            return res.deleted_count > 0
        except Exception as e:
            log.error(f"Failed to delete document: {e}")
            return False

    def delete_product_db(self, product_id: int, store_id: str) -> bool:
        try:
            res = self.products_col.delete_one({"product_id": product_id, "store_id": ObjectId(store_id)})
            self.delete_single_product(product_id, store_id)
            return res.deleted_count > 0
        except Exception as e:
            log.error(f"Failed to delete product from database: {e}")
            return False

    def update_agent(
        self,
        agent_id: str,
        name: Optional[str] = None,
        chat_prompt: Optional[str] = None,
        knowledge_base_id: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        try:
            update_data = {}
            if name is not None:
                update_data["name"] = name
            if chat_prompt is not None:
                update_data["chat_prompt"] = chat_prompt
            if knowledge_base_id is not None:
                update_data["knowledge_base_id"] = [ObjectId(kb_id) for kb_id in knowledge_base_id]
            if metadata is not None:
                update_data["metadata"] = metadata

            if not update_data:
                return True

            res = self.agent_col.update_one({"_id": ObjectId(agent_id)}, {"$set": update_data})
            return res.modified_count > 0 or res.matched_count > 0
        except Exception as e:
            log.error(f"Failed to update agent: {e}")
            return False

    def update_knowledge_base(self, kb_id: str, name: str) -> bool:
        try:
            kb_col = repo.collection("knowledgebases")
            res = kb_col.update_one({"_id": ObjectId(kb_id)}, {"$set": {"name": name}})
            return res.modified_count > 0 or res.matched_count > 0
        except Exception as e:
            log.error(f"Failed to update knowledge base: {e}")
            return False

    def update_document(
        self,
        doc_id: str,
        name: Optional[str] = None,
        doc_type: Optional[str] = None,
        content: Optional[str] = None,
    ) -> bool:
        try:
            update_data = {}
            if name is not None:
                update_data["name"] = name
            if doc_type is not None:
                update_data["type"] = doc_type
            if content is not None:
                update_data["content"] = content

            if not update_data:
                return True

            res = self.document_col.update_one({"_id": ObjectId(doc_id)}, {"$set": update_data})
            return res.modified_count > 0 or res.matched_count > 0
        except Exception as e:
            log.error(f"Failed to update document: {e}")
            return False

    def update_product_db(
        self,
        product_id: int,
        store_id: str,
        title: Optional[str] = None,
        tags: Optional[List[str]] = None,
        price: Optional[float] = None,
        options: Optional[str] = None,
    ) -> bool:
        try:
            update_data = {}
            if title is not None:
                update_data["title"] = title
            if tags is not None:
                update_data["tags"] = tags
            if price is not None:
                update_data["price"] = price
            if options is not None:
                update_data["options"] = options

            if not update_data:
                return True

            res = self.products_col.update_one(
                {"product_id": product_id, "store_id": ObjectId(store_id)},
                {"$set": update_data}
            )
            updated_product = self.products_col.find_one({"product_id": product_id, "store_id": ObjectId(store_id)})
            if updated_product:
                self.add_single_product(updated_product, store_id)
            return res.modified_count > 0 or res.matched_count > 0
        except Exception as e:
            log.error(f"Failed to update product in database: {e}")
            return False

    # ------------------- Knowledge Base QA Generation & Indexing (Batched & Metadata) -------------------
    def _get_knowledge_base_ids_by_agent(self, agent_id: str) -> List[Any]:
        agent = self.agent_col.find_one({"_id": ObjectId(agent_id)}, {"knowledge_base_id": 1})
        if not agent or "knowledge_base_id" not in agent:
            return []
        return [ObjectId(kb_id) for kb_id in agent["knowledge_base_id"]]

    def _get_document_content_chunks(self, knowledge_base_ids: List[str], chunk_size: int = 8000) -> List[str]:
        cursor = self.document_col.find(
            {"knowledge_base_id": {"$in": knowledge_base_ids}}, {"content": 1, "_id": 0}
        )
        chunks = []
        for doc in cursor:
            content = doc.get("content", "")
            for i in range(0, len(content), chunk_size):
                chunks.append(content[i : i + chunk_size])
        return chunks

    async def _get_QA_pairs_llm_batched(self, content_chunks: List[str]) -> List[QAList]:
        if not content_chunks:
            return []

        system_prompt = SystemMessage(
            content=(
                "You are an AI assistant that creates FAQs. Given the document chunk, generate question-answer pairs.\n"
                "Also extract appropriate metadata tags:\n"
                "- department: relevant department (e.g. HR, Finance, Engineering, Sales)\n"
                "- country: countries this content applies to (e.g. India, USA, Global)\n"
                "- year: current year relevant to policy (e.g. 2025)\n"
                "- document_type: document class (e.g. policy, manual, FAQ)"
            )
        )

        prompts = [
            [
                system_prompt,
                HumanMessage(content=f"Extract Question Answer Pairs and metadata from the given doc chunk: {chunk}")
            ]
            for chunk in content_chunks
        ]

        structured_model = LLM_UTILS.get_llm().with_structured_output(QAList)
        try:
            results = await structured_model.abatch(prompts)
            return results
        except Exception as e:
            log.error(f"Error during batched QA generation: {e}")
            return []

    async def _create_points_batched(self, agent_id: str, qa_lists: List[QAList]) -> List[PointStruct]:
        all_qa_pairs: List[QAPair] = []
        for qa_list in qa_lists:
            if qa_list and qa_list.qa_pairs:
                all_qa_pairs.extend(qa_list.qa_pairs)

        if not all_qa_pairs:
            return []

        questions = [qa.question for qa in all_qa_pairs]
        try:
            embeddings = await LLM_UTILS.get_embeddings().aembed_documents(questions)
        except Exception as e:
            log.error(f"Failed to generate batch embeddings: {e}")
            raise

        points = []
        for qa, vector in zip(all_qa_pairs, embeddings):
            payload = {
                "document_id": agent_id,
                "question": qa.question,
                "answer": qa.answer,
                "department": qa.department,
                "country": qa.country,
                "year": qa.year,
                "document_type": qa.document_type,
            }
            points.append(PointStruct(id=str(uuid.uuid4()), vector=vector, payload=payload))
        return points

    async def index_knowledge_base_qa(self, agent_id: str) -> bool:
        try:
            log.info(f"Starting batched QA indexing for agent_id={agent_id}")
            knowledge_base_ids = self._get_knowledge_base_ids_by_agent(agent_id)
            if not knowledge_base_ids:
                log.info(f"No knowledge_base_ids for agent_id={agent_id}, skipping indexing")
                return False

            content_chunks = self._get_document_content_chunks(knowledge_base_ids)
            qa_results = await self._get_QA_pairs_llm_batched(content_chunks)
            if not qa_results:
                log.info(f"No QA generated for agent_id={agent_id}")
                return False

            points = await self._create_points_batched(agent_id, qa_results)
            if not points:
                log.info(f"No points created for agent_id={agent_id}")
                return False

            qdrant_client = LLM_UTILS.get_qdrant()
            batch_size = 100
            for i in range(0, len(points), batch_size):
                batch = points[i : i + batch_size]
                qdrant_client.upsert(
                    collection_name=Config.QDRANT_COLLECTION,
                    points=batch,
                )

            log.info(f"Successfully indexed {len(points)} QA pairs for agent_id={agent_id} in batches.")
            return True
        except Exception as e:
            log.error(f"Error indexing QA doc for agent_id={agent_id}: {e}", exc_info=True)
            return False

    async def index_single_document_qa(self, doc_id: str, agent_id: str) -> bool:
        try:
            log.info(f"Starting QA indexing for doc_id={doc_id} and agent_id={agent_id}")
            doc = self.document_col.find_one({"_id": ObjectId(doc_id)})
            if not doc or not doc.get("content"):
                log.info(f"Document {doc_id} not found or content is empty")
                return False
                
            content = doc.get("content", "")
            chunk_size = 8000
            content_chunks = [content[i : i + chunk_size] for i in range(0, len(content), chunk_size)]
            
            qa_results = await self._get_QA_pairs_llm_batched(content_chunks)
            if not qa_results:
                log.info(f"No QA generated for doc_id={doc_id}")
                return False

            points = await self._create_points_batched(agent_id, qa_results)
            if not points:
                log.info(f"No points created for doc_id={doc_id}")
                return False

            qdrant_client = LLM_UTILS.get_qdrant()
            batch_size = 100
            for i in range(0, len(points), batch_size):
                batch = points[i : i + batch_size]
                qdrant_client.upsert(
                    collection_name=Config.QDRANT_COLLECTION,
                    points=batch,
                )

            log.info(f"Successfully indexed {len(points)} QA pairs for doc_id={doc_id} / agent_id={agent_id}.")
            return True
        except Exception as e:
            log.error(f"Error indexing single document qa: {e}", exc_info=True)
            return False

    def scrape_url_text(self, url: str) -> str:
        try:
            import urllib.request
            req = urllib.request.Request(
                url, 
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
            )
            with urllib.request.urlopen(req, timeout=10) as response:
                html = response.read().decode('utf-8', errors='ignore')
            
            import re
            html = re.sub(r'<(script|style)\b[^>]*>([\s\S]*?)<\/\1>', '', html, flags=re.IGNORECASE)
            html = re.sub(r'<!--[\s\S]*?-->', '', html)
            text = re.sub(r'<[^>]+>', ' ', html)
            text = re.sub(r'\s+', ' ', text).strip()
            return text
        except Exception as e:
            log.error(f"Error scraping URL {url}: {e}")
            raise ValueError(f"Failed to fetch content from URL: {e}")

