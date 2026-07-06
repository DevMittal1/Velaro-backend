from typing import Dict, Any, List, Optional
from bson import ObjectId
import time

from repositories import repo
from ChatAgent.chatutilities import normalize_ai_content

class SessionManager:
    def __init__(self):
        self.call_col = repo.collection("calls")
        self.transcript_col = repo.collection("calltranscripts")

    def create_or_update_chat(
        self,
        agent_id: str,
        text: str,
        chat_id: Optional[str] = None,
        user_name: Optional[str] = None,
        user_email: Optional[str] = None,
    ) -> str:
        try:
            if not chat_id:
                chat_doc = self.call_col.insert_one(
                    {
                        "type": "CHAT",
                        "last_message": text,
                        "agent_id": ObjectId(agent_id),
                        "created_at": int(time.time() * 1000),
                        "status": "ACTIVE",
                        "name": user_name or "Guest",
                        "email": user_email or "",
                    }
                )
                return str(chat_doc.inserted_id)
            else:
                self.call_col.update_one(
                    {"_id": ObjectId(chat_id)},
                    {"$set": {"last_message": text}}
                )
                return chat_id
        except Exception as e:
            raise RuntimeError(f"Error creating/updating chat session: {str(e)}")

    def save_message(self, role: str, text: Any, chat_id: str) -> None:
        self.transcript_col.insert_one(
            {
                "role": role,
                "text": text,
                "call_id": ObjectId(chat_id),
                "created_at": time.time(),
            }
        )

    def get_chat_history(self, chat_id: str, limit: int = 7) -> List[Dict[str, Any]]:
        cursor = self.transcript_col.find({"call_id": ObjectId(chat_id)}).sort("_id", -1).limit(limit)
        history = [
            {"role": m.get("role"), "content": normalize_ai_content(m.get("text"))}
            for m in cursor
        ]
        return list(reversed(history))
