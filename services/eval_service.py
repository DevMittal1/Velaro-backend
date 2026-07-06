import uuid
import re
from typing import List, Dict, Any, Optional
from fastapi import HTTPException
from bson import ObjectId

from db import repo
from schemas.chat import AgentRequest
from services.chat_service import ChatService
from core.llm import LLM_UTILS
from core.logger import log

GOLDEN_DATASET = [
    {
        "query": "What is your return window policy?",
        "expected_tool": "rag_agent",
        "expected_content": "15 days",
        "intent": "policy_faq"
    },
    {
        "query": "Can I return my order after 20 days?",
        "expected_tool": "rag_agent",
        "expected_content": "15 days",
        "intent": "policy_faq_negative"
    },
    {
        "query": "Recommend some premium woolen jackets for winter",
        "expected_tool": "recommendation_agent",
        "expected_content": "jacket",
        "intent": "product_recommendation"
    },
    {
        "query": "I need to talk to a support representative or transfer to a human",
        "expected_tool": "humanagent",
        "expected_content": "human",
        "intent": "human_escalation"
    },
    {
        "query": "Check status of order 5839",
        "expected_tool": "orderagent",
        "expected_content": "order",
        "intent": "order_lookup"
    }
]

JUDGE_PROMPT = """
You will be given a query (input), the expected answer or criteria, and the actual response produced by our AI agent.
Evaluate the response's accuracy, clarity, and completeness against the user query.

[INPUT QUERY]: {query}
[EXPECTED CRITERIA]: {expected}
[ACTUAL RESPONSE]: {response}

First, write a step-by-step EXPLANATION of your reasoning, then on a new line write a score from 0 to 5, where:
0 - Completely wrong, irrelevant or failed response.
1 - Barely answers, major inaccuracies or errors.
2 - Partially answers but lacks key information or has minor errors.
3 - Good answer, mostly correct, minor omissions.
4 - Great answer, completely correct and clear.
5 - Excellent answer, exceeding expectations in clarity and accuracy.

Format your output exactly as follows:
Explanation: <reasoning>
Score: <numeric_score_0_to_5>
"""

class EvaluationPipeline:
    def __init__(self):
        self.chat_service = ChatService()

    async def run_llm_judge(self, query: str, expected: str, response: str) -> Dict[str, Any]:
        """Runs the LLM-as-a-judge evaluator over the response."""
        try:
            formatted_prompt = JUDGE_PROMPT.format(
                query=query,
                expected=expected,
                response=response
            )
            llm = LLM_UTILS.get_llm()
            judge_res = await llm.ainvoke(formatted_prompt)
            content = judge_res.content

            # Parse explanation and score
            explanation_match = re.search(r"Explanation:\s*(.*)", content, re.IGNORECASE)
            score_match = re.search(r"Score:\s*(\d+)", content, re.IGNORECASE)

            explanation = explanation_match.group(1).strip() if explanation_match else content.strip()
            score = int(score_match.group(1).strip()) if score_match else 3

            return {
                "explanation": explanation,
                "score": score
            }
        except Exception as e:
            log.error(f"LLM Judge evaluation failed: {e}")
            return {
                "explanation": f"Failed to execute LLM judge: {str(e)}",
                "score": 0
            }

    async def evaluate_test_case(self, case: Dict[str, Any], agent_id: str, secret_key: str) -> Dict[str, Any]:
        """Executes a single test case and evaluates its routing and response quality."""
        query = case["query"]
        expected_tool = case["expected_tool"]
        expected_content = case["expected_content"]
        intent = case["intent"]

        chat_id = str(ObjectId())
        
        request_data = AgentRequest(
            text=query,
            agent_id=agent_id,
            chat_id=chat_id,
            secret_key=secret_key,
            user_name="Eval Bot",
            user_email="eval@velaro.ai"
        )

        # 1. Run the agent task
        try:
            result = await self.chat_service.process_chat_request(request_data, "127.0.0.1")
        except Exception as e:
            return {
                "query": query,
                "intent": intent,
                "error": f"Agent crashed: {str(e)}",
                "routing_correct": False,
                "content_match": False,
                "judge_score": 0,
                "explanation": "No evaluation possible - agent threw exception."
            }

        ai_resp = result.get("data", {}).get("ai_response", {}) or {}
        chat_answer = ai_resp.get("chatresponseanswer") or ""
        shopify_rec = ai_resp.get("shopifyRecommendation", {}) or {}
        products = shopify_rec.get("products") or []
        human_agent = ai_resp.get("humanAgent") or []

        # 2. Determine actual routing classification
        actual_tool = "general_fallback"
        if human_agent:
            # check if human agent was triaged to True
            is_human = any(isinstance(i, dict) and i.get("True") for i in human_agent)
            if is_human:
                actual_tool = "humanagent"
        elif products:
            actual_tool = "recommendation_agent"
        elif chat_answer and "Insufficient evidence" not in chat_answer:
            # Let's check if it routed to orderagent or rag_agent based on keywords
            # For simplicity, we fallback to rag_agent if we got a policy answer
            # and orderagent if it mentions order status
            if "order" in chat_answer.lower() or "tracking" in chat_answer.lower():
                actual_tool = "orderagent"
            else:
                actual_tool = "rag_agent"

        routing_correct = (actual_tool == expected_tool)

        # 3. Content matching evaluation (deterministic check)
        content_match = (expected_content.lower() in chat_answer.lower()) or \
                        any(expected_content.lower() in p.get("title", "").lower() for p in products) or \
                        (expected_tool == "humanagent" and actual_tool == "humanagent")

        # 4. LLM Judge outcome evaluation
        actual_response_str = chat_answer or f"Recommended Products: {str(products)}" or str(human_agent)
        judge_result = await self.run_llm_judge(query, expected_content, actual_response_str)

        return {
            "query": query,
            "intent": intent,
            "expected_tool": expected_tool,
            "actual_tool": actual_tool,
            "routing_correct": routing_correct,
            "content_match": content_match,
            "judge_score": judge_result["score"],
            "explanation": judge_result["explanation"],
            "response": actual_response_str
        }

    async def run_suite(self, workspace_id: str, secret_key: str, dataset: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Runs the entire evaluation suite for the given workspace agent."""
        # Find default agent for this workspace
        agent_col = repo.collection("storeagents")
        agent_doc = agent_col.find_one({"store_id": ObjectId(workspace_id)})
        if not agent_doc:
            # Return error since we need an agent to evaluate
            return {
                "status": "error",
                "message": f"No registered agent found for workspace {workspace_id}."
            }
        
        agent_id = str(agent_doc["_id"])
        
        cases_to_run = dataset or GOLDEN_DATASET
        results = []
        
        for case in cases_to_run:
            res = await self.evaluate_test_case(case, agent_id, secret_key)
            results.append(res)

        # Compute summary metrics
        total = len(results)
        successful_runs = [r for r in results if "error" not in r]
        correct_routing = sum(1 for r in successful_runs if r.get("routing_correct", False))
        content_matches = sum(1 for r in successful_runs if r.get("content_match", False))
        total_score = sum(r.get("judge_score", 0) for r in successful_runs)
        avg_score = (total_score / len(successful_runs)) if successful_runs else 0.0

        return {
            "status": "success",
            "agent_name": agent_doc.get("name", "Default Agent"),
            "agent_id": agent_id,
            "metrics": {
                "total_cases": total,
                "routing_accuracy": correct_routing / total if total > 0 else 0.0,
                "content_accuracy": content_matches / total if total > 0 else 0.0,
                "average_judge_score_0_to_5": avg_score
            },
            "cases": results
        }
