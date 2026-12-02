"""Streamlit demo for the Instacart grocery recommender.

Run from the project root:   streamlit run app/app.py
Needs models/recommender_bundle.pkl (created by notebook Part 17).
"""
import os
import sys

import pandas as pd
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.recommender import Recommender, load_bundle  # noqa: E402

st.set_page_config(page_title="Grocery Recommender", page_icon="🛒", layout="wide")
BUNDLE_PATH = os.path.join(ROOT, "models", "recommender_bundle.pkl")

if not os.path.exists(BUNDLE_PATH):
    st.error("models/recommender_bundle.pkl not found. Run the notebook through Part 17 and copy "
             "the file into the models/ folder (see README).")
    st.stop()


@st.cache_resource(show_spinner="Loading models...")
def get_rec():
    return Recommender(load_bundle(BUNDLE_PATH))


rec = get_rec()
st.title("🛒 Personalised Grocery Recommender")
st.caption("DSA 4060XA · Instacart Market Basket data · hybrid of ALS matrix factorisation + item-based CF")

tab_cust, tab_new, tab_results = st.tabs(["Existing customer", "New customer (cold start)", "Model results"])

with tab_cust:
    left, right = st.columns([1, 3])
    with left:
        cid = st.selectbox("Customer ID", [int(x) for x in rec.user_ids], index=0)
        k = st.slider("Number of recommendations", 5, 10, 10)
        show_truth = st.checkbox("Mark products from their real next order", value=True)
    u = rec.user_index(cid)
    with right:
        st.subheader("What this customer usually buys")
        st.dataframe(rec.history(u, 10), hide_index=True, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("🔁 Buy it again")
        st.caption("Their own most-bought products (best for predicting the next basket).")
        st.dataframe(rec.table(u, rec.buy_again(u, k), "again", show_truth), hide_index=True, use_container_width=True)
    with c2:
        st.subheader("✨ Discover something new")
        st.caption("Hybrid model, products this customer has never bought.")
        st.dataframe(rec.table(u, rec.discover(u, k), "discover", show_truth), hide_index=True, use_container_width=True)
    with st.expander("Compare with the popularity baseline"):
        st.dataframe(rec.table(u, rec.popular(k, exclude=rec.X[u].indices), "popular", show_truth),
                     hide_index=True, use_container_width=True)
    st.info("Explanations are post-hoc: they show the strongest co-purchase or name/aisle link, "
            "not the internal reasoning of the matrix-factorisation model.")

with tab_new:
    st.write("A new customer has no history. Pick a few products you like and the system blends "
             "co-purchase and name/aisle similarity.")
    names = rec.items["product_name"].to_numpy()
    options = {names[i]: int(i) for i in rec.popular(300)}
    chosen = st.multiselect("Choose 1-5 favourite products", list(options), max_selections=5)
    if chosen:
        out = rec.cold_start([options[c] for c in chosen], 10)
    else:
        st.write("Nothing picked yet, so the fallback is the most popular products:")
        out = rec.popular(10)
    st.dataframe(pd.DataFrame({"Rank": range(1, 11), "Product": names[out],
                               "Aisle": rec.items.loc[out, "aisle"].to_numpy()}),
                 hide_index=True, use_container_width=True)

with tab_results:
    m = rec.b.get("metrics")
    if m is not None:
        cols = [c for c in ["model", "task", "Precision@10", "Recall@10", "NDCG@10", "HitRate@10", "Coverage",
                            "Novelty", "Diversity", "ARP", "LongTail%"] if c in m.columns]
        st.dataframe(m[m["K"] == 10][cols].round(4), hide_index=True, use_container_width=True)
    st.caption("Test set: each customer's most recent order, never used for training or tuning.")
