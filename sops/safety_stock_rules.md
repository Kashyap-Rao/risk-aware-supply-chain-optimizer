# SOP-03: Probabilistic Safety Stock & Demand Surge Policy

## 1. Purpose
Standardize how quantile demand forecasts ($P_{10}, P_{50}, P_{90}$) translate into operational safety buffers.

## 2. Buffer Sizing Guidelines
- **High Volatility Flag:** Any SKU where the surge spread `(P90 - P50) / P50` exceeds **0.35 (35%)** is classified as **Volatile Demand**.
- **Recommended Risk-Aversion Weight ($w$):**
  - **Normal Operations:** $w = 0.6$
  - **Peak Seasonal / Promotional Window:** $w = 0.8 \text{ to } 1.0$
  - **Working Capital Conservation Mode:** $w = 0.2 \text{ to } 0.4$
- **Overstock Guardrail:** If `total_ordered` exceeds `pred_q90` by more than 20%, verify whether the excess is strictly due to the Standard Freight delay haircut (`1 - 0.25 * pred_delay_prob`). If not, cap the order to prevent working capital lock-up.
