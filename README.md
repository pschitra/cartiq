# cartIQ Analytics Dashboard

A Streamlit multipage dashboard analyzing two distinct business questions for cartIQ, a UAE
cart-recovery / checkout-analytics platform:

1. **What drives subscription conversion** (Free → Basic/Premium)
2. **What drives cart recovery success** (Recovered vs. Lost abandoned checkouts)

Built on `data/CartIQ_UAE_Raw.csv` — a **fabricated** dataset (1,500 rows, 33 columns) constructed to
mirror realistic UAE e-commerce cart-recovery patterns, including deliberate data-quality issues
(inconsistent casing, whitespace duplicates, structural missingness, and a target-leakage pair) so the
dashboard can demonstrate how to detect and handle them. **Replace with real data before using this for
actual business decisions.**

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployment (Streamlit Community Cloud)

1. Push this folder to a GitHub repo (keep `data/CartIQ_UAE_Raw.csv` in the repo, or swap in your own
   file at that path).
2. On [share.streamlit.io](https://share.streamlit.io), point a new app at `app.py` in that repo.
3. No secrets/API keys are required — everything runs on the bundled CSV.

## File structure

```
app.py                                # entry point (st.navigation - works with pages in root OR pages/)
Home.py                               # landing page
utils.py                              # shared loading, cleaning, feature sets (self-healing data)
generate_data.py                      # seed-fixed generator for CartIQ_UAE_Raw.csv
requirements.txt
run_tests.py                          # AppTest smoke tests
data/CartIQ_UAE_Raw.csv               # fabricated cart-event data (regenerated automatically if missing)
data/cartiq_merchant_perf_clean.csv   # merchant performance data (1,420 merchants x 21 cols)
pages/
  1_Data_Cleaning.py
  2_Descriptive_Analytics.py
  3_Diagnostic_Analytics.py
  4_Classification_Cart_Outcome.py
  5_Regression_Revenue_Recovered.py
  6_Classification_Subscription_Conversion.py
  7_Clustering_Engagement_Segments.py
  8_Association_Rules.py
  9_Findings_Recommendations.py
  10_Merchant_Performance.py
  11_Merchant_Success_Classification.py
```

## Merchant performance dataset (Tabs 10-11)

`cartiq_merchant_perf_clean.csv` — 1,420 merchant accounts x 21 columns. Key handling notes:
- **Leakage:** `gmv_growth_pct` perfectly separates `merchant_success_tier` (AUC = 1.0 alone)
  because the tier label is defined from GMV growth. Excluded from the Tab 11 classifier; a
  toggle demonstrates the artificially perfect accuracy of including it.
- **Structural missingness:** `days_to_upgrade` is NaN for 100% of Growth-tier merchants (the
  entry tier — no upgrade event exists). Not imputed; excluded from modeling.
- **Cleaning:** platform casing duplicates (SHOPIFY vs Shopify) and region whitespace
  duplicates (' EU' vs 'EU') collapsed; 12 missing `monthly_ad_spend_usd` median-imputed.

## Data dictionary

| Column | Type | Description |
|---|---|---|
| `cart_id` | string | Unique abandoned-cart event ID |
| `merchant_id` | string | Merchant account ID (repeats across carts) |
| `merchant_industry` | categorical | Merchant's product category |
| `merchant_size` | categorical | Small / Medium / Large |
| `emirate` | categorical | Merchant HQ emirate |
| `signup_channel` | categorical | How the merchant found cartIQ |
| `referred_friend` | categorical | Whether the merchant came via referral |
| `subscription_tier` | categorical | Free / Basic / Premium (conversion target source) |
| `months_active` | numeric | Months since merchant signed up |
| `churned` | categorical | Yes/No — **NaN for all Free-tier rows (structural, not random)** |
| `days_to_upgrade` | numeric | Days from signup to paid upgrade — **NaN for Free** |
| `device_type` | categorical | Shopper's device at abandonment |
| `customer_type` | categorical | New / Returning shopper |
| `traffic_source` | categorical | How the shopper arrived at the store |
| `checkout_step_reached` | categorical | Where in checkout the cart was abandoned |
| `payment_method_offered` | categorical | Payment options shown at checkout |
| `cart_value_aed` | numeric | Abandoned cart value (9 missing, median-imputed) |
| `num_items_in_cart` | numeric | Item count |
| `shipping_cost_aed` | numeric | Shipping cost shown |
| `discount_offered` | categorical | Whether a discount was shown pre-abandonment |
| `coupon_value_aed` | numeric | Discount value, if offered |
| `site_visits_before_abandon` | numeric | Pages/sessions before abandoning |
| `num_recovery_channels_used` | numeric | Distinct recovery channels attempted |
| `recovery_channel_used` | categorical | Which channel(s) were used |
| `num_recovery_messages_sent` | numeric | Total recovery messages sent |
| `personalization_score` | numeric | 0–100 AI personalization quality score |
| `channel_match_quality` | categorical | Matched / Not Matched |
| `shopper_engagement_score` | numeric | 1–5 pre-abandonment engagement (9 missing, median-imputed) |
| `response_time_minutes` | numeric | Time to first recovery message |
| `predicted_recovery_score` | numeric | 0–1 model-computed score — **borderline co-outcome, see Tab 4** |
| `items_recovered_count` | numeric | **Leakage** — near-perfectly separates `cart_outcome` |
| `revenue_recovered_aed` | numeric | **Leakage for classification; regression target in Tab 5** |
| `cart_outcome` | categorical | Recovered / Lost — Tab 4 classification target |

## Methodology notes

- **Leakage:** `items_recovered_count` and `revenue_recovered_aed` are excluded from the Tab 4 classifier
  because they are near-deterministic consequences of `cart_outcome`, not independent predictors of it.
  `revenue_recovered_aed` is instead used as the Tab 5 regression target.
- **Structural missingness:** `churned` / `days_to_upgrade` are NaN for every Free-tier merchant because
  those merchants never had a churn event or upgrade date to measure. Not imputed; handled as an explicit
  category / paid-subset analysis throughout.
- **Borderline co-outcome:** `predicted_recovery_score` correlates ~0.77 with `revenue_recovered_aed` and
  may be computed during/after the recovery attempt. Tab 4 lets you toggle it in/out to see the sensitivity
  rather than silently including or excluding it.
- All classification/regression tabs report multiple models with justification for comparing them, full
  diagnostic suites (not just accuracy), and 5-fold cross-validation rather than a single train/test split.
