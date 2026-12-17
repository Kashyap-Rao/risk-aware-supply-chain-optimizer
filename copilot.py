import os
from groq import Groq
from rag_engine import retrieve_sops

def generate_mitigation_plan(sku_row: dict, constraints: dict, api_key: str = None):
    """
    Takes a flagged high-risk SKU from the OR-Tools plan, retrieves relevant SOPs
    from ChromaDB, and calls Groq to generate a cited Escalation Memo & Checklist.
    """
    key = api_key or os.environ.get("GROQ_API_KEY")
    if not key:
        raise ValueError("Missing GROQ_API_KEY. Add it to Streamlit Secrets.")

    # Build a targeted query for RAG based on the SKU's risk profile
    query = (
        f"Category {sku_row['category_name']} has delay probability {sku_row['pred_delay_prob']:.2f}, "
        f"P50 demand {sku_row['pred_q50']:.1f}, P90 demand {sku_row['pred_q90']:.1f}, "
        f"ordered standard {sku_row['order_std']}, expedited {sku_row['order_exp']}. "
        f"Warehouse utilization is {constraints['utilization_pct']:.1f}%. "
        f"What freight escalation, safety stock, capacity triage, and SLA claim rules apply?"
    )

    # Retrieve top 3 matching SOP chunks
    sops = retrieve_sops(query, top_k=3)
    context_blocks = "\n\n".join(
        [f"[Source: {s['source']} | Section: {s['section']}]\n{s['content']}" for s in sops]
    )

    system_prompt = (
        "You are an expert Supply Chain Operations Copilot. "
        "Using ONLY the retrieved SOP policy excerpts and the numerical optimization data provided, "
        "write a concise, structured Escalation Memo & Action Checklist. "
        "Cite exact SOP filenames and sections in brackets (e.g., [carrier_escalation_policy.md | Escalation Triggers]). "
        "Do NOT invent numbers or policies not present in the context."
    )

    user_prompt = f"""
### Flagged SKU Optimization Data
- **Category:** {sku_row['category_name']}
- **Predicted Demand (P10 / P50 / P90):** {sku_row['pred_q10']:.1f} / {sku_row['pred_q50']:.1f} / {sku_row['pred_q90']:.1f} units
- **Actual Realized Demand:** {sku_row['target_demand']:.1f} units
- **Predicted Delay Probability:** {sku_row['pred_delay_prob']*100:.1f}%
- **OR-Tools Order:** {sku_row['order_std']:.1f} Standard | {sku_row['order_exp']:.1f} Expedited
- **Warehouse Utilization:** {constraints['utilization_pct']:.1f}% (Cap: {constraints['warehouse_cap']} units)
- **Freight Rates:** Standard ${constraints['freight_std']:.2f}/unit | Expedited ${constraints['freight_exp']:.2f}/unit
- **Late SLA Penalty:** ${constraints['sla_fee']:.2f}/unit

### Retrieved SOP Policies
{context_blocks}

Provide:
1. **Risk Diagnosis** (2–3 sentences linking the ML/OR numbers to the triggered SOP thresholds)
2. **Action Checklist** (3–4 bullet points with exact approval levels & citations)
3. **SLA / Recovery Step** (1–2 sentences citing claim evidence if delays occur)
"""

    client = Groq(api_key=key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=600,
    )

    return response.choices[0].message.content, sops
