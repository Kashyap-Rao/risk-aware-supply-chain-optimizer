# SOP-01: Carrier Delay & Expedited Freight Escalation Policy

## 1. Purpose
Define when planners must upgrade inbound replenishment orders from Standard Freight to Expedited First-Class Freight during predicted carrier disruptions.

## 2. Escalation Triggers
- **Critical Delay Threshold (Tier 1):** If predicted delay probability (`pred_delay_prob`) exceeds **0.70 (70%)** AND the unit stockout penalty is greater than **2.0× the expedited freight premium** (`freight_exp - freight_std`), planners must evaluate Expedited Freight for at least 30%–50% of the order quantity.
- **Moderate Delay Watch (Tier 2):** If `pred_delay_prob` is between **0.50 and 0.70**, retain Standard Freight but increase the safety stock buffer toward $P_{75}$–$P_{90}$ and notify the receiving hub 24 hours in advance.

## 3. Approval Matrix
- **Expedited Spend < $1,500/day:** Auto-approved by Supply Chain Analyst / automated MILP plan.
- **Expedited Spend $1,500–$5,000/day:** Requires Regional Logistics Manager sign-off within 4 hours.
- **Expedited Spend > $5,000/day:** Requires VP of Operations approval and vendor SLA claim initiation.
