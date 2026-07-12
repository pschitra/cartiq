"""
Generates data/CartIQ_UAE_Raw.csv — 1,500 abandoned-cart events x 33 columns —
with every property the dashboard documents:

- Target-leakage pair: items_recovered_count & revenue_recovered_aed are ~0 for
  Lost carts and positive for Recovered carts (near-perfect separation).
- Borderline co-outcome: predicted_recovery_score correlates ~0.77 with
  revenue_recovered_aed.
- Structural missingness: churned & days_to_upgrade are NaN for every Free-tier
  merchant (they never converted, so there is nothing to measure).
- Deliberate cleaning issues: leading-whitespace emirates (' Dubai'), casing
  inconsistencies in merchant_industry ('GROCERY'), 9 missing cart_value_aed,
  9 missing shopper_engagement_score.
- Multicollinear engagement-volume block (messages ~ channels ~ site visits)
  so the Tab 5 VIF diagnostic has something real to find.
- Four latent engagement archetypes so Tab 7's clustering finds real segments.
- Mobile carts abandon disproportionately at the Payment Info step; CoD is a
  large share of offered payment methods (UAE market pattern in Tab 3).

Run:  python generate_data.py
"""

import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 1500
N_MERCHANTS = 420

# ---------------------------------------------------------------- merchants
IND = ["Fashion", "Electronics", "Grocery", "Beauty", "Home & Furniture", "Sports", "Toys"]
IND_P = [0.22, 0.18, 0.15, 0.12, 0.12, 0.11, 0.10]
SIZES = ["Small", "Medium", "Large"]
EMIRATES = ["Dubai", "Abu Dhabi", "Sharjah", "Ajman", "Ras Al Khaimah", "Fujairah", "Umm Al Quwain"]
EMIRATE_P = [0.42, 0.25, 0.15, 0.07, 0.05, 0.04, 0.02]
CHANNELS_SIGNUP = ["Organic Search", "Paid Ads", "Referral", "Partner Agency", "Social Media"]
CH_P = [0.28, 0.24, 0.18, 0.14, 0.16]

m_ids = np.array([f"M{1000+i}" for i in range(N_MERCHANTS)])
m_ind = rng.choice(IND, N_MERCHANTS, p=IND_P)
m_size = rng.choice(SIZES, N_MERCHANTS, p=[0.50, 0.33, 0.17])
m_emirate = rng.choice(EMIRATES, N_MERCHANTS, p=EMIRATE_P)
m_channel = rng.choice(CHANNELS_SIGNUP, N_MERCHANTS, p=CH_P)
m_referred = rng.choice(["Yes", "No"], N_MERCHANTS, p=[0.28, 0.72])
m_months = rng.integers(1, 25, N_MERCHANTS)

# subscription conversion (Free -> Basic/Premium), driven by signup channel & referral
ch_lift = {"Referral": 0.75, "Partner Agency": 0.45, "Organic Search": 0.10,
           "Paid Ads": -0.10, "Social Media": -0.30}
z_conv = (np.vectorize(ch_lift.get)(m_channel)
          + 0.55 * (m_referred == "Yes")
          + 0.03 * (m_months - 12)
          + rng.normal(0, 0.9, N_MERCHANTS))
p_conv = 1 / (1 + np.exp(-(z_conv + 0.18)))
m_converted = rng.random(N_MERCHANTS) < p_conv
tier = np.where(m_converted,
                rng.choice(["Basic", "Premium"], N_MERCHANTS, p=[0.62, 0.38]), "Free")
m_days_up = np.where(m_converted, rng.gamma(2.2, 22, N_MERCHANTS).round(), np.nan)
m_churn = np.where(m_converted,
                   np.where(rng.random(N_MERCHANTS) < 0.22, "Yes", "No"), None)

# ---------------------------------------------------------------- carts (rows)
midx = rng.integers(0, N_MERCHANTS, N)

# four latent engagement archetypes -> real clusters for Tab 7
# profile: (visits, channels, personalization, engagement, response_time_mean, value_mult)
ARCH = {
    0: dict(name="high-touch power users", p=0.24, visits=8, ch=3.4, pers=82, eng=4.3, rt=25, vm=1.45),
    1: dict(name="steady mid-market", p=0.34, visits=5, ch=2.4, pers=64, eng=3.3, rt=90, vm=1.00),
    2: dict(name="low-touch minimalists", p=0.27, visits=2.4, ch=1.3, pers=45, eng=2.2, rt=260, vm=0.75),
    3: dict(name="high-value slow responders", p=0.15, visits=6, ch=2.0, pers=58, eng=3.0, rt=420, vm=1.7),
}
arch = rng.choice(list(ARCH), N, p=[ARCH[k]["p"] for k in ARCH])
A = lambda key: np.array([ARCH[a][key] for a in arch], dtype=float)

site_visits = np.clip(rng.poisson(A("visits")) + 1, 1, 15)
n_channels = np.clip(rng.poisson(A("ch")) + 1, 1, 4)
# messages built FROM channels & visits -> multicollinear block for the VIF story
n_messages = np.clip((2.6 * n_channels + 0.55 * site_visits
                      + rng.normal(0, 1.6, N)).round(), 1, 25).astype(int)
personalization = np.clip(rng.normal(A("pers"), 11, N), 5, 99).round(1)
engagement = np.clip(rng.normal(A("eng"), 0.55, N), 1, 5).round(2)
response_time = np.clip(rng.gamma(1.8, A("rt") / 1.8, N), 2, 1400).round(1)

device = rng.choice(["Mobile", "Desktop", "Tablet"], N, p=[0.62, 0.30, 0.08])
cust_type = rng.choice(["New", "Returning"], N, p=[0.55, 0.45])
traffic = rng.choice(["Instagram", "Google", "Direct", "Email", "TikTok", "Facebook"],
                     N, p=[0.24, 0.22, 0.15, 0.12, 0.14, 0.13])

# checkout step: mobile skews hard to Payment Info (Tab 3 narrative)
STEPS = ["Cart Review", "Shipping Info", "Payment Info", "Order Confirmation"]
step_p = {"Mobile": [0.20, 0.24, 0.44, 0.12],
          "Desktop": [0.28, 0.28, 0.26, 0.18],
          "Tablet": [0.26, 0.27, 0.31, 0.16]}
step = np.array([rng.choice(STEPS, p=step_p[d]) for d in device])

# payment methods: CoD-heavy in Grocery/Fashion (UAE trust dynamics)
PAY = ["Card Only", "Card + CoD", "CoD Only", "Card + Wallet"]
pay_p = {"Grocery": [0.10, 0.42, 0.33, 0.15], "Fashion": [0.15, 0.44, 0.24, 0.17],
         "Electronics": [0.30, 0.36, 0.10, 0.24], "Beauty": [0.20, 0.42, 0.18, 0.20],
         "Home & Furniture": [0.22, 0.40, 0.18, 0.20], "Sports": [0.24, 0.40, 0.16, 0.20],
         "Toys": [0.18, 0.44, 0.20, 0.18]}
industry_row = m_ind[midx]
pay = np.array([rng.choice(PAY, p=pay_p[i]) for i in industry_row])

IND_VALUE = {"Electronics": 620, "Home & Furniture": 540, "Fashion": 260, "Sports": 240,
             "Beauty": 180, "Toys": 160, "Grocery": 140}
cart_value = (np.vectorize(IND_VALUE.get)(industry_row) * A("vm")
              * rng.lognormal(0, 0.45, N)).clip(25, 6000).round(2)
n_items = np.clip(rng.poisson(np.where(industry_row == "Grocery", 7, 3)) + 1, 1, 25)
shipping = np.where(cart_value > 300, 0.0, rng.uniform(5, 30, N).round(2))
discount = rng.choice(["Yes", "No"], N, p=[0.40, 0.60])
coupon = np.where(discount == "Yes", (cart_value * rng.uniform(0.05, 0.2, N)).round(2), 0.0)

rec_channel = rng.choice(["Email", "WhatsApp", "SMS", "Push Notification", "Multi-channel"],
                         N, p=[0.28, 0.26, 0.16, 0.10, 0.20])
# channel match more likely when personalization is high
match = np.where(rng.random(N) < 1 / (1 + np.exp(-(personalization - 58) / 14)),
                 "Matched", "Not Matched")

# ---------------------------------------------------------------- recovery outcome
step_eff = {"Cart Review": -0.35, "Shipping Info": -0.05, "Payment Info": 0.10,
            "Order Confirmation": 0.55}
z_rec = (0.035 * (personalization - 60)
         + 0.85 * (match == "Matched")
         + 0.34 * (n_channels - 2)
         + np.vectorize(step_eff.get)(step)
         + 0.30 * (engagement - 3)
         - 0.0011 * (response_time - 150)
         + 0.18 * (discount == "Yes")
         + rng.normal(0, 0.95, N))
cut = np.quantile(z_rec, 1 - 0.42)                       # ~42% recovered
recovered = z_rec > cut
cart_outcome = np.where(recovered, "Recovered", "Lost")

# leakage pair: definitions of success, not predictors
revenue_rec = np.where(recovered, (cart_value * rng.uniform(0.55, 1.0, N)).round(2), 0.0)
items_rec = np.where(recovered, np.maximum(1, rng.binomial(n_items, 0.72)), 0)

# borderline co-outcome: tuned to corr ~0.77 with revenue_recovered_aed
rev_scaled = (revenue_rec - revenue_rec.mean()) / revenue_rec.std()
prs_raw = 0.95 * rev_scaled + 0.35 * (z_rec - z_rec.mean()) / z_rec.std() + rng.normal(0, 0.62, N)
predicted_rec = (1 / (1 + np.exp(-prs_raw))).round(3)

# ---------------------------------------------------------------- assemble
df = pd.DataFrame({
    "cart_id": [f"CART{100000+i}" for i in range(N)],
    "merchant_id": m_ids[midx],
    "merchant_industry": industry_row,
    "merchant_size": m_size[midx],
    "emirate": m_emirate[midx],
    "signup_channel": m_channel[midx],
    "referred_friend": m_referred[midx],
    "subscription_tier": tier[midx],
    "months_active": m_months[midx],
    "churned": pd.Series(m_churn[midx]),
    "days_to_upgrade": m_days_up[midx],
    "device_type": device,
    "customer_type": cust_type,
    "traffic_source": traffic,
    "checkout_step_reached": step,
    "payment_method_offered": pay,
    "cart_value_aed": cart_value,
    "num_items_in_cart": n_items,
    "shipping_cost_aed": shipping,
    "discount_offered": discount,
    "coupon_value_aed": coupon,
    "site_visits_before_abandon": site_visits,
    "num_recovery_channels_used": n_channels,
    "recovery_channel_used": rec_channel,
    "num_recovery_messages_sent": n_messages,
    "personalization_score": personalization,
    "channel_match_quality": match,
    "shopper_engagement_score": engagement,
    "response_time_minutes": response_time,
    "predicted_recovery_score": predicted_rec,
    "items_recovered_count": items_rec,
    "revenue_recovered_aed": revenue_rec,
    "cart_outcome": cart_outcome,
})

# ---------------------------------------------------------------- inject cleaning issues
idx = rng.choice(N, 99, replace=False)
df.loc[idx[:40], "emirate"] = " " + df.loc[idx[:40], "emirate"]           # whitespace dupes
df.loc[idx[40:65], "merchant_industry"] = df.loc[idx[40:65], "merchant_industry"].str.upper()
df.loc[idx[65:90], "merchant_industry"] = df.loc[idx[65:90], "merchant_industry"].str.lower()
df.loc[rng.choice(N, 9, replace=False), "cart_value_aed"] = np.nan        # 9 missing
df.loc[rng.choice(N, 9, replace=False), "shopper_engagement_score"] = np.nan

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "CartIQ_UAE_Raw.csv")
os.makedirs(os.path.dirname(out), exist_ok=True)
df.to_csv(out, index=False)

# ---------------------------------------------------------------- verification
print(f"Rows: {len(df)} | Cols: {df.shape[1]}")
print(f"Recovered: {(df.cart_outcome=='Recovered').mean():.1%} | "
      f"Converted (paid tiers): {(df.subscription_tier!='Free').mean():.1%}")
print(f"Leakage separation - revenue: Lost {df.loc[df.cart_outcome=='Lost','revenue_recovered_aed'].mean():.1f} "
      f"vs Recovered {df.loc[df.cart_outcome=='Recovered','revenue_recovered_aed'].mean():.1f} | "
      f"items: {df.loc[df.cart_outcome=='Lost','items_recovered_count'].mean():.2f} vs "
      f"{df.loc[df.cart_outcome=='Recovered','items_recovered_count'].mean():.2f}")
print(f"corr(predicted_recovery_score, revenue_recovered): "
      f"{df.predicted_recovery_score.corr(df.revenue_recovered_aed):.3f}  (target ~0.77)")
free = df[df.subscription_tier == "Free"]
print(f"Structural missingness - churned NaN for Free: {free.churned.isna().mean():.0%} "
      f"({len(free)} Free rows); days_to_upgrade NaN for Free: {free.days_to_upgrade.isna().mean():.0%}")
print(f"Cleaning issues - emirate whitespace rows: {(df.emirate != df.emirate.str.strip()).sum()}, "
      f"industry casing rows: {(df.merchant_industry != df.merchant_industry.str.strip().str.title()).sum()}, "
      f"missing cart_value: {df.cart_value_aed.isna().sum()}, missing engagement: {df.shopper_engagement_score.isna().sum()}")
mob = df.groupby('device_type')['checkout_step_reached'].apply(lambda s: (s=='Payment Info').mean())
print("Payment-Info abandonment share by device:", mob.round(2).to_dict())
print("Recovery by match:", df.groupby('channel_match_quality')['cart_outcome']
      .apply(lambda s: (s=='Recovered').mean()).round(3).to_dict())
