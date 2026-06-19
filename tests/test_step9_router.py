import sys
import os

# Add root directory to python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.router import QueryRouter

def test_router():
    print("Initializing QueryRouter...")
    try:
        router = QueryRouter()
    except ValueError as e:
        print(f"\n[!] Router initialization failed with configuration error: {e}")
        print("This is expected since GEMINI_API_KEY is not configured yet in config/.env.")
        print("Please update config/.env with a valid GEMINI_API_KEY to run this test successfully.")
        return

    queries = [
        ("Does the contract include a force majeure clause?", "absence"),
        ("Which contract has the riskiest liability clause?", "comparative"),
        ("Which contracts contain auto-renewal clauses?", "aggregation"),
        ("What are all the payment deadlines?", "timeline"),
        ("Which contracts lack a force majeure clause AND what are their payment deadlines?", None) # compound query
    ]
    
    for idx, (q, expected_agent) in enumerate(queries):
        print(f"\nRouting Query {idx+1}: {repr(q)}")
        plan = router.route_query(q)
        print(f"  Reasoning: {plan.reasoning}")
        for st_idx, task in enumerate(plan.sub_tasks):
            print(f"  Sub-task {st_idx+1}: Agent={repr(task.agent)} | Sub-query={repr(task.query)}")
            
        if expected_agent:
            assert plan.sub_tasks[0].agent == expected_agent, f"Expected routing to {expected_agent}, got {plan.sub_tasks[0].agent}"
        else:
            # Compound query validation
            agents_triggered = [t.agent for t in plan.sub_tasks]
            assert "absence" in agents_triggered, "Expected 'absence' agent to be triggered"
            assert "timeline" in agents_triggered, "Expected 'timeline' agent to be triggered"
            
    print("\n[+] QueryRouter verification passed successfully!")

if __name__ == "__main__":
    test_router()
