# SOP-02: Warehouse Capacity Bottleneck & Triage Rules

## 1. Purpose
Guide inventory allocation when total recommended replenishment volume exceeds daily physical warehouse capacity (`warehouse_cap`).

## 2. Priority Tiers (During Capacity Crunch)
When warehouse utilization exceeds **95%**, allocate scarce pallet space in strict descending order of **Stockout Penalty per Unit of Space**:
1. **Priority A (Core Revenue Drivers):** High-turnover, high-margin SKUs (e.g., Cleats, Women's Apparel) with high $P_{90} - P_{50}$ demand volatility. Never cut below $P_{50}$ median demand.
2. **Priority B (Stable Margin SKUs):** Moderate-demand items with low delay risk (`pred_delay_prob < 0.50`). Hold at $P_{50}$ without extra surge buffer.
3. **Priority C (Bulky / High-Unit-Cost Items):** Low-velocity or capital-intensive SKUs (e.g., Fishing, Camping & Hiking). Defer up to 50% of replenishment to the next operating cycle when budget or space is constrained.

## 3. Overflow Mitigation
If total $P_{50}$ demand across all SKUs exceeds warehouse capacity by >10%, activate temporary cross-docking or delay non-urgent inbound Standard orders by 48 hours.
