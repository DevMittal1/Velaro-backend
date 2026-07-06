import asyncio
import json
import sys
from bson import ObjectId

from db import repo
from services.eval_service import EvaluationPipeline

async def main():
    print("==================================================")
    print("          VelaroAI Agent Evaluation Run          ")
    print("==================================================")
    
    # 1. Fetch a user session to execute evaluations against
    user_col = repo.collection("users")
    user = user_col.find_one()
    if not user:
        print("❌ Error: No registered users found in the database.")
        print("Please sign up or run the app first to register a workspace user.")
        sys.exit(1)
        
    workspace_id = str(user["workspace_id"])
    keys_col = repo.collection("workspaceskeys")
    key_doc = keys_col.find_one({"workspace_id": user["workspace_id"], "is_delete": False})
    
    if not key_doc:
        print("❌ Error: No active secret key found for workspace.")
        sys.exit(1)
        
    secret_key = key_doc["key"]
    print(f"User: {user.get('name')} | Email: {user.get('email')}")
    print(f"Workspace ID: {workspace_id}")
    print(f"Running evaluation against target agent...")
    
    pipeline = EvaluationPipeline()
    result = await pipeline.run_suite(workspace_id, secret_key)
    
    if result.get("status") == "error":
        print(f"❌ Error: {result.get('message')}")
        sys.exit(1)
        
    print("\n================ METRICS SUMMARY ================")
    metrics = result["metrics"]
    print(f"Total Test Cases:       {metrics['total_cases']}")
    print(f"Routing Accuracy:       {metrics['routing_accuracy'] * 100:.1f}%")
    print(f"Content Match Accuracy: {metrics['content_accuracy'] * 100:.1f}%")
    print(f"Avg LLM Judge (0-5):    {metrics['average_judge_score_0_to_5']:.2f} / 5.0")
    print("=================================================")
    
    print("\nDetailed Cases:")
    for idx, case in enumerate(result["cases"], 1):
        print(f"\n[{idx}] Query: \"{case.get('query')}\"")
        print(f"    Intent:         {case.get('intent')}")
        if "error" in case:
            print(f"    ❌ ERROR:       {case['error']}")
        else:
            print(f"    Expected Tool:  {case.get('expected_tool')}")
            print(f"    Actual Tool:    {case.get('actual_tool', 'N/A')}")
            print(f"    Routing Correct: {case.get('routing_correct', 'N/A')}")
            print(f"    Content Match:   {case.get('content_match', 'N/A')}")
            print(f"    Judge Score:     {case.get('judge_score', 0)} / 5")
            print(f"    Explanation:     {case.get('explanation', 'N/A')}")
            print(f"    Response:        {case.get('response', 'N/A')[:120]}...")
        
    # Write to a JSON file for logging/CI purposes
    output_path = "eval_results.json"
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n✓ Saved detailed execution results to {output_path}\n")

if __name__ == "__main__":
    # Ensure config loading and async loop works
    from core.config import Config
    asyncio.run(main())
