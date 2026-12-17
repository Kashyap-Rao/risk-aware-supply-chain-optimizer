from rag_engine import retrieve_sops

TEST_CASES = [
    {
        "query": "Predicted delay probability is 0.78 and stockout penalty is 3x the expedited freight premium. Should we use air freight?",
        "expected_source": "carrier_escalation_policy.md",
    },
    {
        "query": "Expedited freight spend is $3,200 today. Who needs to approve this?",
        "expected_source": "carrier_escalation_policy.md",
    },
    {
        "query": "Warehouse utilization hit 98%. Should we cut Cleats or Fishing gear first?",
        "expected_source": "warehouse_capacity_triage.md",
    },
    {
        "query": "What risk-aversion weight w should we use during a peak promotional window?",
        "expected_source": "safety_stock_rules.md",
    },
    {
        "query": "Total ordered exceeds P90 by more than 20%. How do we guard against overstock?",
        "expected_source": "safety_stock_rules.md",
    },
    {
        "query": "A standard shipment arrived 4 days late. What rebate can we claim and what evidence is required?",
        "expected_source": "sla_penalty_guidelines.md",
    },
]

def run_eval(top_k=2):
    hits = 0
    for i, tc in enumerate(TEST_CASES, 1):
        results = retrieve_sops(tc["query"], top_k=top_k)
        sources = [r["source"] for r in results]
        passed = tc["expected_source"] in sources
        hits += int(passed)
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] Case {i}: Expected '{tc['expected_source']}' | Retrieved: {sources}")

    hit_rate = (hits / len(TEST_CASES)) * 100
    print(f"\n=== RAG Retrieval Evaluation (Top-{top_k}) ===")
    print(f"Hit Rate: {hits}/{len(TEST_CASES)} ({hit_rate:.1f}%)")

if __name__ == "__main__":
    run_eval(top_k=2)
