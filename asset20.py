# asset3.py
"""
Asset Allocation Planner with Risk (Streamlit + Matplotlib)
No Plotly dependency — clean, lightweight, and fully functional.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from datetime import datetime
import io
import base64

# ----------------- PAGE CONFIG -----------------
st.set_page_config(page_title="Asset Allocation Plan with Risk", layout="wide")

# ----------------- ASSET DATA -----------------
ASSET_STATS = {
    "US Equity": (0.08, 0.17),
    "Global Equity": (0.075, 0.16),
    "Emerging Markets": (0.10, 0.25),
    "US Bonds": (0.03, 0.06),
    "Corporate Bonds": (0.04, 0.08),
    "High Yield Bonds": (0.05, 0.12),
    "Gold": (0.02, 0.18),
    "Cash": (0.01, 0.01),
    "Real Estate (REITs)": (0.06, 0.20),
}

RISK_PROFILES = {
    "Conservative": {
        "US Equity": 0.10,
        "Global Equity": 0.10,
        "US Bonds": 0.40,
        "Corporate Bonds": 0.20,
        "Cash": 0.20,
    },
    "Balanced": {
        "US Equity": 0.25,
        "Global Equity": 0.20,
        "Emerging Markets": 0.10,
        "US Bonds": 0.20,
        "Corporate Bonds": 0.10,
        "Gold": 0.05,
        "Real Estate (REITs)": 0.10,
    },
    "Aggressive": {
        "US Equity": 0.35,
        "Global Equity": 0.25,
        "Emerging Markets": 0.15,
        "High Yield Bonds": 0.05,
        "Gold": 0.10,
        "Real Estate (REITs)": 0.10,
    },
}

# ----------------- FUNCTIONS -----------------
def normalize_alloc(alloc):
    total = sum(alloc.values())
    return {k: v / total for k, v in alloc.items()} if total > 0 else alloc

def portfolio_stats(alloc):
    mu, var = 0, 0
    for asset, w in alloc.items():
        r, s = ASSET_STATS.get(asset, (0.04, 0.12))
        mu += w * r
        var += (w * s) ** 2
    return mu, np.sqrt(var)

def monte_carlo(init, monthly, years, mu, sigma, sims=1000, freq=12):
    steps = int(years * freq)
    dt = 1 / freq
    vals = np.zeros((sims, steps + 1))
    vals[:, 0] = init
    for t in range(1, steps + 1):
        z = np.random.normal(0, 1, sims)
        growth = np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)
        vals[:, t] = vals[:, t - 1] * growth + monthly
    return vals

def summarize_sim(results, freq):
    steps = results.shape[1] - 1
    years = np.arange(0, steps + 1) / freq
    return pd.DataFrame({
        "Year": years,
        "P5": np.percentile(results, 5, axis=0),
        "P25": np.percentile(results, 25, axis=0),
        "Median": np.percentile(results, 50, axis=0),
        "P75": np.percentile(results, 75, axis=0),
        "P95": np.percentile(results, 95, axis=0)
    })

def download_link(df, filename="data.csv"):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    return f'<a href="data:file/csv;base64,{b64}" download="{filename}">📥 Download CSV</a>'

# ----------------- SIDEBAR -----------------
st.sidebar.header("Input Parameters")
initial = st.sidebar.number_input("Initial Investment (₹)", 0.0, 1e8, 100000.0, step=1000.0)
monthly = st.sidebar.number_input("Monthly Contribution (₹)", 0.0, 1e7, 5000.0, step=500.0)
years = st.sidebar.slider("Investment Horizon (Years)", 1, 40, 10)
risk = st.sidebar.selectbox("Risk Profile", list(RISK_PROFILES.keys()))
sims = st.sidebar.slider("Monte Carlo Simulations", 100, 5000, 1000, 100)
freq = st.sidebar.selectbox("Compounding per Year", [1, 4, 12], index=2)
custom = st.sidebar.checkbox("Manual Allocation")

# ----------------- MAIN -----------------
st.title("📊 Asset Allocation Plan with Risk")

if custom:
    st.subheader("Custom Allocation")
    alloc = {}
    for asset in ASSET_STATS.keys():
        val = st.slider(f"{asset} (%)", 0.0, 100.0, 0.0)
        alloc[asset] = val / 100
else:
    st.subheader(f"Suggested Allocation for {risk}")
    alloc = RISK_PROFILES[risk]

alloc = normalize_alloc(alloc)
alloc_df = pd.DataFrame({
    "Asset": list(alloc.keys()),
    "Weight (%)": [round(v * 100, 2) for v in alloc.values()]
})
st.dataframe(alloc_df, use_container_width=True)

mu, sigma = portfolio_stats(alloc)
st.markdown(f"**Expected Annual Return (μ):** {mu:.2%}")
st.markdown(f"**Estimated Volatility (σ):** {sigma:.2%}")

# ----------------- SIMULATION -----------------
if st.button("Run Simulation"):
    with st.spinner("Running Monte Carlo simulation..."):
        results = monte_carlo(initial, monthly, years, mu, sigma, sims=sims, freq=freq)
        summary = summarize_sim(results, freq)

    st.success("✅ Simulation Complete!")

    # Line chart
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(summary["Year"], summary["Median"], label="Median", color="blue")
    ax.fill_between(summary["Year"], summary["P25"], summary["P75"], color="blue", alpha=0.2, label="25th–75th Percentile")
    ax.fill_between(summary["Year"], summary["P5"], summary["P95"], color="gray", alpha=0.2, label="5th–95th Percentile")
    ax.set_xlabel("Years")
    ax.set_ylabel("Portfolio Value (₹)")
    ax.set_title("Portfolio Growth Projection (Monte Carlo Simulation)")
    ax.legend()
    st.pyplot(fig)

    # Histogram of final values
    final_vals = results[:, -1]
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.hist(final_vals, bins=40, color="teal", alpha=0.7)
    ax2.set_xlabel("Final Portfolio Value (₹)")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Distribution of Final Portfolio Values")
    st.pyplot(fig2)

    # Stats table
    stats = {
        "Mean": np.mean(final_vals),
        "Median": np.median(final_vals),
        "5th %ile": np.percentile(final_vals, 5),
        "95th %ile": np.percentile(final_vals, 95)
    }
    stats_df = pd.DataFrame(stats, index=["₹ Value"]).T
    st.table(stats_df.style.format("₹{:.0f}"))

    st.markdown(download_link(summary, "simulation_summary.csv"), unsafe_allow_html=True)

st.markdown("---")
st.caption(f"© {datetime.now().year} | Educational purpose only — not financial advice.")
