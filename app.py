"""
House Price Prediction — Streamlit app.

Run locally:
    pip install streamlit numpy
    streamlit run app.py

Uses a multi-variable linear regression model trained on historical
house sale data. Features: area, bedrooms, bathrooms, age, location_score.
Target: price in thousands of USD.
"""

import numpy as np
import streamlit as st

# ---------------------------------------------------------------------------
# Trained model (coefficients extracted from mv_lr.pkl)
# ---------------------------------------------------------------------------
FEATURES = ["area", "bedrooms", "bathrooms", "age", "location_score"]
COEF = np.array([0.49898419, 6.36460636, 8.88836069, -1.47145535, 16.31867745])
INTERCEPT = -5.741714200682964
RESIDUAL_STD = 25.0  # thousands of USD


def predict(area, bedrooms, bathrooms, age, location_score):
    x = np.array([area, bedrooms, bathrooms, age, location_score])
    y_thousands = INTERCEPT + float(np.dot(COEF, x))
    price = max(0.0, y_thousands) * 1000
    band = RESIDUAL_STD * 1.96 * 1000
    low = max(0.0, price - band)
    high = price + band

    contributions = [
        (name, val, coef * val * 1000)
        for name, val, coef in zip(FEATURES, x, COEF)
    ]
    contributions.sort(key=lambda c: abs(c[2]), reverse=True)
    return price, low, high, contributions


LABELS = {
    "area": "Living area (sq ft)",
    "bedrooms": "Bedrooms",
    "bathrooms": "Bathrooms",
    "age": "Age of the house",
    "location_score": "Location score",
}


def confidence(area, age, location_score):
    score = 3
    if area < 500 or area > 8000:
        score -= 1
    if age > 80:
        score -= 1
    if location_score <= 2 or location_score >= 10:
        score -= 1
    return "high" if score >= 3 else "medium" if score == 2 else "low"


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="House Price Predictor", page_icon="🏡", layout="centered")

st.title("🏡 House Price Predictor")
st.caption("AI-powered estimate using a multi-variable linear regression model.")

with st.form("features"):
    col1, col2 = st.columns(2)
    with col1:
        area = st.number_input("Living area (sq ft)", 100, 50000, 1500, step=50)
        bedrooms = st.number_input("Bedrooms", 0, 20, 3)
        bathrooms = st.number_input("Bathrooms", 0, 20, 2)
    with col2:
        age = st.number_input("Age of the house (years)", 0, 200, 10)
        location_score = st.slider("Location score (1 = worst, 10 = best)", 1, 10, 7)

    submitted = st.form_submit_button("Estimate price", use_container_width=True)

if submitted:
    price, low, high, contributions = predict(area, bedrooms, bathrooms, age, location_score)
    conf = confidence(area, age, location_score)

    st.markdown("### Estimated market price")
    st.metric(label="Predicted price", value=f"${price:,.0f}")
    st.write(f"**95% range:** ${low:,.0f} — ${high:,.0f}")

    badge = {"high": "🟢 High", "medium": "🟡 Medium", "low": "🔴 Low"}[conf]
    st.write(f"**Confidence:** {badge}")

    st.markdown("### Key price drivers")
    for name, value, dollars in contributions[:4]:
        sign = "+" if dollars >= 0 else "−"
        st.write(f"- **{LABELS[name]}** ({value:g}) → {sign}${abs(dollars):,.0f}")

    with st.expander("How this works"):
        st.write(
            "This estimate is produced by a multi-variable linear regression "
            "model trained on historical house sale data. It combines the "
            "living area, number of bedrooms and bathrooms, the age of the "
            "property, and a location score to project the market price."
        )
        st.code(
            "price ≈ "
            + " + ".join(f"{c:.4f}·{f}" for c, f in zip(COEF, FEATURES))
            + f" + ({INTERCEPT:.4f})   (in $1,000s)",
            language="text",
        )
