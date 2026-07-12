"""
Shared utilities for the cartIQ Analytics Dashboard.
Handles data loading, cleaning, and common feature-set definitions so every
page works from the exact same cleaned dataframe and the same documented
list of leakage variables.
"""
import os
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "CartIQ_UAE_Raw.csv")


def _ensure_data():
    """Regenerate the dataset if it's missing (seed-fixed generator -> identical file)."""
    if not os.path.exists(DATA_PATH):
        import subprocess, sys
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        subprocess.run([sys.executable, os.path.join(BASE_DIR, "generate_data.py")],
                       cwd=BASE_DIR, check=True)

# ---------------------------------------------------------------------------
# Column groupings used consistently across pages
# ---------------------------------------------------------------------------
NUMERIC_COLS = [
    "months_active", "cart_value_aed", "num_items_in_cart", "shipping_cost_aed",
    "coupon_value_aed", "site_visits_before_abandon", "num_recovery_channels_used",
    "num_recovery_messages_sent", "personalization_score", "shopper_engagement_score",
    "response_time_minutes", "predicted_recovery_score", "items_recovered_count",
    "revenue_recovered_aed",
]

CATEGORICAL_COLS = [
    "merchant_industry", "merchant_size", "emirate", "signup_channel", "referred_friend",
    "subscription_tier", "device_type", "customer_type", "traffic_source",
    "checkout_step_reached", "payment_method_offered", "discount_offered",
    "recovery_channel_used", "channel_match_quality", "cart_outcome",
]

# Leakage variables: near-perfectly separate cart_outcome because they are
# measured AFTER (and as a direct consequence of) recovery succeeding or failing.
LEAKAGE_VARS = ["items_recovered_count", "revenue_recovered_aed"]

# Variables that only exist for merchants who converted to a paid plan.
STRUCTURALLY_MISSING = ["churned", "days_to_upgrade"]

# Feature set for Tab 4 (classify cart_outcome) -- leakage vars excluded.
CLASSIFICATION_FEATURES = [
    "merchant_industry", "merchant_size", "device_type", "customer_type",
    "traffic_source", "checkout_step_reached", "payment_method_offered",
    "cart_value_aed", "num_items_in_cart", "shipping_cost_aed", "discount_offered",
    "coupon_value_aed", "site_visits_before_abandon", "num_recovery_channels_used",
    "recovery_channel_used", "num_recovery_messages_sent", "personalization_score",
    "channel_match_quality", "shopper_engagement_score", "response_time_minutes",
    "months_active",
]
# predicted_recovery_score is intentionally NOT in the base list above --
# it's a borderline co-outcome (see Tab 4 write-up); pages let the user toggle it in/out.

# Feature set for Tab 5 (regress revenue_recovered_aed) -- same process
# variables, minus cart_outcome / items_recovered_count / predicted_recovery_score.
REGRESSION_FEATURES = [c for c in CLASSIFICATION_FEATURES]

# Feature set for Tab 6 (classify subscription conversion).
CONVERSION_FEATURES = [
    "signup_channel", "referred_friend", "personalization_score",
    "num_recovery_channels_used", "num_recovery_messages_sent",
    "shopper_engagement_score", "merchant_industry", "merchant_size",
    "checkout_step_reached", "response_time_minutes",
]

# Feature set for Tab 7 (clustering) -- behavioral/engagement only.
CLUSTERING_FEATURES = [
    "months_active", "site_visits_before_abandon", "num_recovery_channels_used",
    "num_recovery_messages_sent", "personalization_score", "shopper_engagement_score",
    "response_time_minutes", "cart_value_aed", "num_items_in_cart", "coupon_value_aed",
]

# Feature set for Tab 8 (association rules) -- categorical only.
ASSOCIATION_CATEGORICALS = [
    "merchant_industry", "checkout_step_reached", "payment_method_offered",
    "device_type", "customer_type", "traffic_source", "subscription_tier",
    "cart_outcome", "discount_offered", "channel_match_quality",
    "recovery_channel_used", "signup_channel", "referred_friend",
]


def split_num_cat(X, features):
    """Robustly split feature columns into (numeric, categorical) lists.
    Uses pandas dtype checking rather than `dtype == object`, since newer
    pandas versions may represent strings with a dedicated string dtype
    instead of object dtype.
    """
    cat_cols = [c for c in features if not pd.api.types.is_numeric_dtype(X[c])]
    num_cols = [c for c in features if c not in cat_cols]
    return num_cols, cat_cols


@st.cache_data
def load_raw():
    _ensure_data()
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_clean():
    """
    Returns (clean_df, cleaning_log) where cleaning_log is a list of dicts
    documenting each fix made, with before/after counts, for Tab 1.
    """
    df = load_raw().copy()
    log = []

    # --- 1. Emirate whitespace duplicates ---
    before_unique = df["emirate"].nunique()
    before_counts = df["emirate"].value_counts().to_dict()
    df["emirate"] = df["emirate"].str.strip()
    after_unique = df["emirate"].nunique()
    log.append({
        "step": "Strip leading/trailing whitespace in `emirate`",
        "detail": f"Collapsed {before_unique} raw category values down to {after_unique} clean emirates "
                  f"(e.g. ' Dubai' and 'Dubai' were being counted separately).",
        "before": before_counts,
        "after": df["emirate"].value_counts().to_dict(),
    })

    # --- 2. Merchant industry casing ---
    before_unique_i = df["merchant_industry"].nunique()
    before_counts_i = df["merchant_industry"].value_counts().to_dict()
    df["merchant_industry"] = df["merchant_industry"].str.strip().str.title()
    df["merchant_industry"] = df["merchant_industry"].replace({"Home & Furniture": "Home & Furniture"})
    after_unique_i = df["merchant_industry"].nunique()
    log.append({
        "step": "Standardize casing in `merchant_industry`",
        "detail": f"Collapsed {before_unique_i} raw category values down to {after_unique_i} clean industries "
                  f"(e.g. 'GROCERY' and 'Grocery' were being counted separately).",
        "before": before_counts_i,
        "after": df["merchant_industry"].value_counts().to_dict(),
    })

    # --- 3. Structural missingness in churned / days_to_upgrade ---
    free_mask = df["subscription_tier"] == "Free"
    n_free = int(free_mask.sum())
    n_missing_churn = int(df.loc[free_mask, "churned"].isna().sum())
    n_missing_days = int(df.loc[free_mask, "days_to_upgrade"].isna().sum())
    log.append({
        "step": "Flag structural missingness in `churned` and `days_to_upgrade`",
        "detail": (
            f"All {n_missing_churn}/{n_free} Free-tier rows have NaN for `churned`, and "
            f"{n_missing_days}/{n_free} have NaN for `days_to_upgrade`. This is NOT random missingness -- "
            f"these merchants never converted to a paid plan, so there is no churn event and no "
            f"upgrade date to measure. We do NOT impute these columns. Downstream, churn is analyzed "
            f"only on the paid-merchant subset (Basic + Premium), and Free is treated as its own explicit "
            f"category ('Free / Never Converted') wherever it is relevant, rather than being silently dropped."
        ),
        "before": None,
        "after": None,
    })

    # --- 4. Median imputation for the two small (<1%) missing numeric fields ---
    for col in ["cart_value_aed", "shopper_engagement_score"]:
        n_missing = int(df[col].isna().sum())
        pct = n_missing / len(df) * 100
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        log.append({
            "step": f"Median-impute `{col}`",
            "detail": (
                f"{n_missing} missing values ({pct:.2f}% of rows) -- small enough to justify median "
                f"imputation rather than dropping rows or building a missingness model. "
                f"Imputed with median = {median_val:.2f}. This justification is stated explicitly rather "
                f"than imputed silently, per the leakage/missingness policy for this dashboard."
            ),
            "before": n_missing,
            "after": int(df[col].isna().sum()),
        })

    df["converted"] = np.where(df["subscription_tier"] == "Free", 0, 1)

    return df, log


# ---------------------------------------------------------------------------
# Merchant performance dataset (cartiq_merchant_perf_clean.csv)
# ---------------------------------------------------------------------------
def _merchant_path():
    """Find the merchant CSV in data/ or the repo root (upload-location tolerant)."""
    for cand in (os.path.join(BASE_DIR, "data", "cartiq_merchant_perf_clean.csv"),
                 os.path.join(BASE_DIR, "cartiq_merchant_perf_clean.csv")):
        if os.path.exists(cand):
            return cand
    return None

# gmv_growth_pct is LEAKAGE for merchant_success_tier: the tier label is defined
# from GMV growth, so it separates the classes perfectly (AUC = 1.0 on its own).
MERCHANT_LEAKAGE = ["gmv_growth_pct"]

# days_to_upgrade is structurally missing for every Growth-tier merchant --
# Growth is the entry tier, so there was never an upgrade event to measure.
MERCHANT_STRUCTURAL = ["days_to_upgrade"]

MERCHANT_FEATURES = [
    "platform_integration", "region", "current_subscription_tier",
    "merchant_size_segment", "tech_stack_complexity", "top_friction_point",
    "checkout_sessions_initiated", "api_calls_count", "months_on_platform",
    "merchant_age_months", "checkout_optimizations_deployed",
    "monthly_ad_spend_usd", "total_sku_count", "customer_satisfaction_score",
    "recovered_carts_count", "payment_gateway_match", "avg_support_ticket_tat",
]

MERCHANT_NUMERIC = [
    "checkout_sessions_initiated", "api_calls_count", "months_on_platform",
    "merchant_age_months", "gmv_growth_pct", "checkout_optimizations_deployed",
    "monthly_ad_spend_usd", "total_sku_count", "customer_satisfaction_score",
    "recovered_carts_count", "avg_support_ticket_tat",
]


@st.cache_data
def load_merchant_raw():
    path = _merchant_path()
    if path is None:
        st.error(
            "**`cartiq_merchant_perf_clean.csv` was not found in the repository.** "
            "This dataset is real source data and cannot be regenerated. "
            "Upload the file to your GitHub repo (either the repo root or a `data/` folder "
            "both work), then reboot the app (Manage app -> Reboot)."
        )
        st.stop()
    return pd.read_csv(path)


@st.cache_data
def load_merchant_clean():
    """Returns (clean_df, cleaning_log) for the merchant performance data.
    The file is named *_clean.csv but still carries real issues -- documented
    and fixed here with the same before/after discipline as Tab 1.
    """
    df = load_merchant_raw().copy()
    log = []

    # 1. platform casing duplicates (SHOPIFY vs Shopify, WOOCOMMERCE vs WooCommerce)
    before = df["platform_integration"].value_counts().to_dict()
    n_before = df["platform_integration"].nunique()
    df["platform_integration"] = df["platform_integration"].str.strip().str.title()
    df["platform_integration"] = df["platform_integration"].replace({"Woocommerce": "WooCommerce"})
    log.append({
        "step": "Standardize casing in `platform_integration`",
        "detail": f"Collapsed {n_before} raw values down to {df['platform_integration'].nunique()} "
                  "platforms ('SHOPIFY' and 'Shopify' were separate categories).",
        "before": before, "after": df["platform_integration"].value_counts().to_dict(),
    })

    # 2. region whitespace duplicates (' EU', ' US ')
    before = df["region"].value_counts().to_dict()
    n_before = df["region"].nunique()
    df["region"] = df["region"].str.strip()
    log.append({
        "step": "Strip whitespace in `region`",
        "detail": f"Collapsed {n_before} raw values down to {df['region'].nunique()} regions "
                  "(' EU' and 'EU' were being counted separately).",
        "before": before, "after": df["region"].value_counts().to_dict(),
    })

    # 3. structural missingness: days_to_upgrade for Growth tier
    growth = df["current_subscription_tier"] == "Growth"
    log.append({
        "step": "Flag structural missingness in `days_to_upgrade`",
        "detail": (f"{int(df.loc[growth, 'days_to_upgrade'].isna().sum())}/{int(growth.sum())} "
                   "Growth-tier merchants have NaN days_to_upgrade (100%) vs 0% for "
                   "Professional/Enterprise. Growth is the entry tier -- these merchants never "
                   "upgraded, so there is no upgrade date to measure. NOT imputed; the column is "
                   "excluded from modeling and upgrade-time analysis runs on upgraded tiers only."),
        "before": None, "after": None,
    })

    # 4. median-impute the small random gap in ad spend
    n_missing = int(df["monthly_ad_spend_usd"].isna().sum())
    med = df["monthly_ad_spend_usd"].median()
    df["monthly_ad_spend_usd"] = df["monthly_ad_spend_usd"].fillna(med)
    log.append({
        "step": "Median-impute `monthly_ad_spend_usd`",
        "detail": f"{n_missing} missing values ({n_missing/len(df)*100:.1f}% of rows) -- small "
                  f"enough to justify median imputation ({med:,.0f}).",
        "before": n_missing, "after": 0,
    })

    df["high_performer"] = (df["merchant_success_tier"] == "High Performer").astype(int)
    return df, log
