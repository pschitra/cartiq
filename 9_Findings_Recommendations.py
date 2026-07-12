import streamlit as st
from utils import load_clean

st.set_page_config(page_title="Findings & Recommendations | cartIQ", page_icon="✅", layout="wide")
st.title("✅ Tab 9 — Findings & Prescriptive Recommendations")

df, _ = load_clean()

st.markdown(
    """
    ### What genuinely predicts each outcome (post-leakage-correction)

    | Business question | Strongest process-level signals (Tabs 4/5/6) |
    |---|---|
    | Cart recovery (`cart_outcome` / `revenue_recovered_aed`) | `personalization_score`, `channel_match_quality`, `num_recovery_channels_used`, `checkout_step_reached` |
    | Subscription conversion (`converted`) | `personalization_score`, `response_time_minutes`, `signup_channel`, `referred_friend` |

    **Overlap candidate:** `personalization_score` shows up as an important driver in *both* models —
    the same AI-personalization quality that helps recover a merchant's abandoned cart also appears
    associated with that merchant upgrading their own cartIQ plan. This is the single strongest candidate
    lever serving both business goals simultaneously (see Tab 3 and Tab 6 for the supporting evidence).
    """
)

st.divider()
st.markdown(
    """
    ### Prescriptive actions

    1. **Proactive re-personalization for low-`personalization_score` carts.** Tab 4's feature importance
       and Tab 3's scatter/box plots both point to this as a lever independent of raw message volume —
       worth testing before simply sending more recovery messages.
    2. **Channel-match audits.** Tab 3 shows a visible gap in `revenue_recovered_aed` between "Matched"
       and "Not Matched" channel quality — auditing which merchants/segments are getting mismatched
       channels is a concrete, low-risk next step.
    3. **Segment-targeted messaging using the Tab 7 clusters.** Rather than one generic recovery flow,
       route each engagement segment to the channel mix and cadence that segment's cluster profile
       responds to best.
    4. **Payment-method-aware recovery flows.** Tab 3's payment-method breakdown by industry suggests
       Cash-on-Delivery-heavy categories may need different recovery messaging (e.g. reassurance/trust
       framing) than card-first categories — validate against current UAE payments research before
       committing budget.
    5. **Investigate the `checkout_step_reached = Payment Info` drop-off** highlighted in Tab 3 as a
       UX/friction fix, independent of any recovery-messaging lever.
    """
)

st.divider()
st.markdown("### Limitations — stated plainly")
st.warning(
    """
    - **This is observational data, not causal.** A `personalization_score` "predicting" `revenue_recovered_aed`
      is correlational and could reflect selection effects — e.g. cartIQ's algorithm may already route its
      best personalization to merchants/carts that were going to recover anyway (higher intent, higher
      cart value, etc.), not a discovered lever guaranteed to work if forced onto every cart.
    - **`predicted_recovery_score` remains ambiguous** (Tab 4) — if it's computed *after* early signs of
      recovery, its apparent predictive power is partly circular. Treat any model results that used it as
      an upper bound, not a guarantee.
    - **This entire dataset is fabricated** for demonstration purposes and does not reflect cartIQ's actual
      merchants, carts, or outcomes. Before acting on any finding above, replace `CartIQ_UAE_Raw.csv` with
      real production data and re-run every tab — the relationships here were partly hand-constructed to
      illustrate the analytical structure (leakage, structural missingness, VIF, etc.), not to represent
      genuine business signal.
    - **Cluster and rule-mining results are sample-size sensitive** — segments identified on 1,500 rows may
      not be stable; re-validate with a larger production dataset before using them to drive spend.
    """
)
