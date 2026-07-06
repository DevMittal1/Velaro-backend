from typing import Optional
from bson import ObjectId
import time

from repositories import repo
from logger import log
from config import Config

class RateLimiter:
    def __init__(self):
        self.subscription_col = repo.collection("subscriptions")
        self.workspace_keys_col = repo.collection("workspaceskeys")
        # In-memory store: key -> list of timestamps
        self._history = {}

    def is_rate_limited(self, identifier: str) -> bool:
        """
        Sliding window rate limit check.
        Returns True if the identifier has exceeded the configured limits.
        """
        now = time.time()
        window = Config.RATE_LIMIT_WINDOW
        limit = Config.RATE_LIMIT_REQUESTS

        if identifier not in self._history:
            self._history[identifier] = []

        # Keep only timestamps within the sliding window
        self._history[identifier] = [ts for ts in self._history[identifier] if now - ts < window]

        if len(self._history[identifier]) >= limit:
            log.warning(f"Rate limit exceeded for key {identifier}")
            return True

        self._history[identifier].append(now)
        return False

    def validate_workspace_and_subscription(self, secret_key: str) -> Optional[str]:
        """
        Validates the workspace key and subscription status.
        Returns the workspace ID string if valid, raises ValueError otherwise.
        """
        workspace = self.workspace_keys_col.find_one(
            {"key": secret_key.lower(), "is_delete": False}
        )
        if not workspace:
            raise ValueError("Invalid secret key")

        workspace_id = workspace.get("workspace_id")
        subscription = self.subscription_col.find_one(
            {"workspace_id": ObjectId(workspace_id), "is_active": True},
            {"chat_token_limit_left": 1},
        )
        if not subscription or subscription.get("chat_token_limit_left", 0) <= 0:
            raise ValueError("No active subscription or chat token limit reached")

        return str(workspace_id)

    def deduct_chat_limit(self, workspace_id: str) -> None:
        """Decrement chat token limit in the active subscription."""
        try:
            self.subscription_col.update_one(
                {
                    "workspace_id": ObjectId(workspace_id),
                    "chat_token_limit_left": {"$gt": 0},
                },
                {"$inc": {"chat_token_limit_left": -1}},
            )
        except Exception as e:
            log.warning(f"Failed to deduct chat limit: {e}")
