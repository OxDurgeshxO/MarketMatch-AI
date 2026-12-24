"""
MarketMatch-AI: Customer Segmentation Studio
============================================
Streamlit app: K-Means customer segments, a lookalike finder, CSV export of a segment,
a campaign ROI simulator and live clustering diagnostics.
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="MarketMatch-AI | Customer Analytics Studio",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        padding: 24px 28px;
        border-radius: 16px;
        border-left: 6px solid #38bdf8;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.2);
        margin-bottom: 24px;
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #ffffff;
        letter-spacing: -0.5px;
        margin: 0;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #94a3b8;
        margin-top: 6px;
    }
    .badge-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 700;
        margin-right: 8px;
        background: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.3);
    }
    .metric-card {
        background: #1e293b;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }
    .metric-val {
        font-size: 1.8rem;
        font-weight: 800;
        color: #f8fafc;
    }
    .metric-lbl {
        font-size: 0.8rem;
        font-weight: 600;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 4px;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. DATA INGESTION & CACHING
# -----------------------------------------------------------------------------
@st.cache_data
def load_rfm_data():
    path = os.path.join("data", "ecommerce_rfm_customers.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

@st.cache_data
def load_legacy_data():
    path = os.path.join("data", "mall_customers_legacy.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        if "Annual Income (k$)" in df.columns:
            df = df.rename(columns={"Annual Income (k$)": "Income", "Spending Score (1-100)": "Score", "Genre": "Gender"})
        return df
    return None

RFM_FEATURES = ["Recency", "Frequency", "Monetary"]
REQUIRED_COLUMNS = ["CustomerID"] + RFM_FEATURES
MIN_ROWS = 20
MAX_ROWS = 5000  # ponytail: silhouette and DBSCAN compare every pair of rows; sample them to go higher

def read_customer_file(file):
    """Return (customers, rows skipped, error message) for an uploaded CSV."""
    try:
        data = pd.read_csv(file)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        return None, 0, "This file could not be read as a CSV. Save it as a CSV with UTF-8 encoding and try again."

    data.columns = data.columns.astype(str).str.strip()
    missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing:
        return None, 0, f"This file is missing {len(missing)} required column(s): {', '.join(missing)}."

    data[RFM_FEATURES] = data[RFM_FEATURES].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    usable = data["CustomerID"].notna() & (data[RFM_FEATURES] >= 0).all(axis=1)
    skipped = int((~usable).sum())
    data = data[usable].reset_index(drop=True)
    if len(data) < MIN_ROWS or len(data[RFM_FEATURES].drop_duplicates()) < MIN_ROWS:
        return None, skipped, (
            f"This file has too few usable customers ({len(data)}). It needs at least {MIN_ROWS} rows with different values, "
            "and Recency, Frequency and Monetary must be numbers of 0 or more."
        )
    if len(data) > MAX_ROWS:
        return None, skipped, f"This file has {len(data):,} customers. The app can handle up to {MAX_ROWS:,}."

    data["AOV"] = (data["Monetary"] / data["Frequency"].where(data["Frequency"] > 0)).round(2)
    return data, skipped, None

@st.cache_data
def score_each_k(X, true_groups=None):
    """K-Means inertia and silhouette for every K on the slider, plus agreement with known groups if there are any."""
    rows = []
    for k in range(2, 9):
        model = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        row = {"K": k, "Inertia": model.inertia_, "Silhouette": silhouette_score(X, model.labels_)}
        if true_groups is not None:
            row["Agreement with true personas"] = adjusted_rand_score(true_groups, model.labels_)
        rows.append(row)
    return pd.DataFrame(rows)

# Sidebar Dataset Selection
st.sidebar.title("⚡ MarketMatch-AI")
st.sidebar.markdown("---")

dataset_mode = st.sidebar.selectbox(
    "📊 Ingested Customer Dataset",
    ["E-Commerce RFM (4,000 Customers)", "Classic Mall Benchmark (200 Customers)", "Custom CSV Upload"]
)

if dataset_mode == "E-Commerce RFM (4,000 Customers)":
    raw_df = load_rfm_data()
    is_rfm = True
    features = ["Recency", "Frequency", "Monetary"]
elif dataset_mode == "Classic Mall Benchmark (200 Customers)":
    raw_df = load_legacy_data()
    is_rfm = False
    features = ["Income", "Score"]
else:
    is_rfm = True
    features = RFM_FEATURES
    uploaded = st.sidebar.file_uploader("Upload CSV Dataset", type=["csv"])
    raw_df, skipped_rows, upload_error = read_customer_file(uploaded) if uploaded else (None, 0, None)
    if raw_df is None:
        if upload_error:
            st.error(upload_error)
        st.info(
            "**Upload a CSV in the sidebar.** It needs these columns: `CustomerID`, `Recency` (days since the last order), "
            "`Frequency` (number of orders) and `Monetary` (total spend)."
        )
        sample = load_rfm_data()
        if sample is not None:
            st.download_button("Download a sample file", sample[REQUIRED_COLUMNS].head(200).to_csv(index=False), "marketmatch_sample.csv", "text/csv")
        st.stop()
    if skipped_rows:
        st.warning(f"Skipped {skipped_rows:,} row(s) with a blank, negative or non-numeric value.")

if raw_df is None:
    st.error("Dataset not found. Please ensure data/ directory contains customer records.")
    st.stop()

df = raw_df.copy()

# Sidebar Hyperparameters
st.sidebar.markdown("### ⚙️ Cluster Hyperparameters")
n_clusters = st.sidebar.slider("Number of Segments (K)", min_value=2, max_value=8, value=5)
eps = st.sidebar.slider("Odd Records Check: Radius (DBSCAN)", min_value=0.2, max_value=2.0, value=0.8, step=0.1)
min_samples = st.sidebar.slider("Odd Records Check: Minimum Neighbours", min_value=3, max_value=20, value=10)

# -----------------------------------------------------------------------------
# 3. PREPROCESSING & MODELING
# -----------------------------------------------------------------------------
X_raw = df[features].copy()
X_log = np.log1p(X_raw)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_log)

# K-Means Clustering
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
df["Cluster_ID"] = kmeans.fit_predict(X_scaled)
sil_score = silhouette_score(X_scaled, df["Cluster_ID"])

# GMM Probabilistic Clustering
gmm = GaussianMixture(n_components=n_clusters, covariance_type="full", random_state=42)
gmm.fit(X_scaled)
gmm_probs = gmm.predict_proba(X_scaled)
df["GMM_Cluster"] = gmm.predict(X_scaled)
df["Confidence"] = gmm_probs.max(axis=1).round(3)

# DBSCAN is only used to flag records that have few similar neighbours
dbscan = DBSCAN(eps=eps, min_samples=min_samples)
df["DBSCAN_Cluster"] = dbscan.fit_predict(X_scaled)
outliers_count = int((df["DBSCAN_Cluster"] == -1).sum())

# Assign Dynamic Business Personas
if is_rfm and n_clusters == 5:
    cluster_means = df.groupby("Cluster_ID")[features].mean()
    cluster_means["R_rank"] = cluster_means["Recency"].rank(ascending=True)
    cluster_means["F_rank"] = cluster_means["Frequency"].rank(ascending=False)
    cluster_means["M_rank"] = cluster_means["Monetary"].rank(ascending=False)
    cluster_means["Composite"] = cluster_means["R_rank"] + cluster_means["F_rank"] + cluster_means["M_rank"]
    sorted_cids = cluster_means.sort_values(by="Composite").index.tolist()
    
    persona_names = [
        "👑 Champions (Whales)",
        "⭐ Loyal Regulars",
        "🌱 Potential Loyalists",
        "⚠️ At-Risk Customers",
        "💤 Hibernating / Lost"
    ]
    persona_map = {cid: persona_names[i] for i, cid in enumerate(sorted_cids)}
    df["Customer_Segment"] = df["Cluster_ID"].map(persona_map)
else:
    df["Customer_Segment"] = df["Cluster_ID"].apply(lambda x: f"Segment #{x + 1}")

SEGMENT_ADVICE = {
    "👑 Champions (Whales)": (st.info, "VIP Concierge access, early preview of new collections, and referral bonuses."),
    "⭐ Loyal Regulars": (st.success, "Loyalty rewards program, bundle upsells, and subscription membership perks."),
    "🌱 Potential Loyalists": (st.warning, "Welcome incentives, product onboarding guides, and free shipping promos."),
    "⚠️ At-Risk Customers": (st.error, "Automated win-back email sequence, limited-time reactivation discount coupon."),
    "💤 Hibernating / Lost": (st.caption, "Low-cost re-engagement survey and clearance sale notifications."),
}

# k-NN Lookalike Engine
# Euclidean, not cosine: cosine ignores size, so a small and a large spender looked identical.
nn_model = NearestNeighbors(n_neighbors=10, metric="euclidean")
nn_model.fit(X_scaled)

# -----------------------------------------------------------------------------
# 4. TOP HERO HEADER & OVERVIEW KPIS
# -----------------------------------------------------------------------------
st.markdown("""
<div class="hero-box">
    <div style="margin-bottom: 8px;">
        <span class="badge-pill">DEMO ON SYNTHETIC DATA</span>
    </div>
    <div class="hero-title">⚡ MarketMatch-AI: Customer Segmentation Studio</div>
    <div class="hero-subtitle">Group customers by how recently, how often and how much they buy, then find similar ones</div>
</div>
""", unsafe_allow_html=True)

# Top 4 KPI Metrics
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-val">{len(df):,}</div>
        <div class="metric-lbl">Total Profiles</div>
    </div>
    """, unsafe_allow_html=True)
with kpi2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-val" style="color: #38bdf8;">{n_clusters}</div>
        <div class="metric-lbl">Active Segments</div>
    </div>
    """, unsafe_allow_html=True)
with kpi3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-val" style="color: #34d399;">{sil_score:.3f}</div>
        <div class="metric-lbl">Silhouette Quality</div>
    </div>
    """, unsafe_allow_html=True)
with kpi4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-val" style="color: #f87171;">{outliers_count} ({outliers_count/len(df)*100:.1f}%)</div>
        <div class="metric-lbl">Odd Records</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 5. TABS NAVIGATION INTERFACE
# -----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🌐 2D & 3D Segment Visualizer",
    "🎯 Lookalike Audience Matcher & Exporter",
    "💰 Segment Financials & Marketing ROI",
    "📈 Optimization Diagnostics"
])

# -----------------------------------------------------------------------------
# TAB 1: 2D & 3D SEGMENT VISUALIZER
# -----------------------------------------------------------------------------
with tab1:
    st.subheader("Interactive Multi-Dimensional Customer Clusters")
    st.caption("Rotate, zoom, and inspect customer profiles in 3D feature space.")
    
    col_v1, col_v2 = st.columns([1.6, 1])
    
    with col_v1:
        if is_rfm:
            fig3d = px.scatter_3d(
                df, x="Recency", y="Frequency", z="Monetary",
                color="Customer_Segment",
                hover_data=["CustomerID", "AOV"] + (["TopCategory"] if "TopCategory" in df.columns else []),
                title="3D E-Commerce Customer Segments (Recency × Frequency × Monetary)",
                template="plotly_dark",
                color_discrete_sequence=px.colors.qualitative.Bold,
                height=520
            )
            fig3d.update_traces(marker=dict(size=4, opacity=0.85))
            st.plotly_chart(fig3d, width="stretch")
        else:
            fig2d = px.scatter(
                df, x="Income", y="Score",
                color="Customer_Segment",
                hover_data=["CustomerID"],
                title="2D Customer Segments (Income × Spending Score)",
                template="plotly_dark",
                color_discrete_sequence=px.colors.qualitative.Bold,
                height=520
            )
            st.plotly_chart(fig2d, width="stretch")
            
    with col_v2:
        st.markdown("##### 🏷️ Cluster Business Archetypes")
        summary_table = df.groupby("Customer_Segment").agg({
            "CustomerID": "count",
            features[0]: "mean",
            features[1]: "mean",
            features[2] if len(features) > 2 else features[1]: "mean"
        }).round(1).rename(columns={"CustomerID": "Count"})
        summary_table["Share"] = (summary_table["Count"] / len(df) * 100).apply(lambda x: f"{x:.1f}%")
        st.dataframe(summary_table, width="stretch")
        
        st.markdown("##### 💡 Strategic Marketing Recommendations")
        for seg in summary_table.index:
            if seg in SEGMENT_ADVICE:
                show, advice = SEGMENT_ADVICE[seg]
                show(f"**{seg}:** {advice}")
        if not summary_table.index.isin(SEGMENT_ADVICE).any():
            st.caption("Recommendations are written for the five customer segments, so they only appear for order data with K = 5.")

# -----------------------------------------------------------------------------
# TAB 2: LOOKALIKE AUDIENCE MATCHER & EXPORTER
# -----------------------------------------------------------------------------
with tab2:
    st.subheader("Lookalike Finder & Segment Export")
    st.write("Finds the customers closest to the one you select, nearest first. The difference columns show how each match compares with that customer.")
    
    col_rec1, col_rec2 = st.columns([1, 1.6])
    
    with col_rec1:
        st.markdown("##### 🔍 Lookalike Profiler")
        selected_id = st.selectbox("Select Benchmark CustomerID:", df["CustomerID"].tolist(), index=0)
        num_recs = st.slider("Number of Lookalikes to Retrieve", min_value=3, max_value=15, value=5)
        
        target_idx = df[df["CustomerID"] == selected_id].index[0]
        _, indices = nn_model.kneighbors([X_scaled[target_idx]], n_neighbors=num_recs + 1)
        
        # Drop the selected customer by index: an exact duplicate can be listed before it.
        match_idx = [i for i in indices[0] if i != target_idx][:num_recs]
        recs_df = df.iloc[match_idx][["CustomerID", "Customer_Segment"] + features].copy()
        diff_labels = {"Frequency": "Orders difference", "Monetary": "Spend difference ($)"} if is_rfm else {f: f"{f} difference" for f in features}
        for feature, label in diff_labels.items():
            recs_df[label] = (recs_df[feature] - df.loc[target_idx, feature]).round(2)
        recs_df = recs_df[["CustomerID", *diff_labels.values(), "Customer_Segment"] + features]
        
        st.markdown("##### 📁 Export a Segment as CSV")
        if dataset_mode != "Custom CSV Upload":
            st.caption("Contains customer numbers and scores only. There are no emails or phone numbers, so ad platforms cannot match it directly.")
        export_segment = st.selectbox("Select Segment to Export:", ["All Customers"] + df["Customer_Segment"].unique().tolist())
        
        if export_segment == "All Customers":
            export_df = df
        else:
            export_df = df[df["Customer_Segment"] == export_segment]
            
        csv_data = export_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label=f"📥 Download '{export_segment}' CSV ({len(export_df):,} customers)",
            data=csv_data,
            file_name=f"marketmatch_audience_{export_segment.replace(' ', '_').lower()}.csv",
            mime="text/csv",
            width="stretch"
        )
        
    with col_rec2:
        target_row = df.iloc[target_idx]
        st.markdown(f"""
        **Benchmark Customer:** `#{target_row['CustomerID']}` | **Segment:** `{target_row['Customer_Segment']}`  
        *Recency:* {target_row['Recency'] if is_rfm else 'N/A'} days | *Frequency:* {target_row['Frequency'] if is_rfm else 'N/A'} orders | *Monetary:* ${target_row['Monetary'] if is_rfm else target_row.get('Income', 'N/A'):,.2f}
        """)
        st.dataframe(
            recs_df, width="stretch", hide_index=True,
            column_config={label: st.column_config.NumberColumn(format="%+.0f") for label in diff_labels.values()}
        )
        
        # Radar chart of target vs lookalike mean
        st.markdown("##### Profile Attribute Comparison")
        fig_bar = px.bar(
            recs_df, x="CustomerID", y="Monetary" if is_rfm else features[0],
            color="Customer_Segment", title="Lookalike Spend Comparison ($)",
            template="plotly_dark", height=280
        )
        st.plotly_chart(fig_bar, width="stretch")

# -------------------------------------------------------------
# TAB 3: SEGMENT FINANCIALS & MARKETING ROI
# -------------------------------------------------------------
with tab3:
    st.subheader("Segment Revenue Contribution & Marketing ROI Simulator")
    st.write("See where revenue comes from, and estimate whether a campaign would pay for itself.")
    
    col_fin1, col_fin2 = st.columns([1, 1.2])
    
    with col_fin1:
        if is_rfm:
            fig_rev = px.pie(
                df, names="Customer_Segment", values="Monetary",
                title="Gross Revenue Share by Customer Segment",
                template="plotly_dark", hole=0.45,
                color_discrete_sequence=px.colors.qualitative.Bold
            )
            st.plotly_chart(fig_rev, width="stretch")
        else:
            fig_pie = px.pie(df, names="Customer_Segment", title="Customer Distribution", template="plotly_dark")
            st.plotly_chart(fig_pie, width="stretch")
            
    with col_fin2:
        st.markdown("##### 📈 Campaign ROI Simulator")
        if not is_rfm:
            st.info("This dataset has no spending in dollars, so a campaign return cannot be calculated. Choose the e-commerce dataset.")
        else:
            target_campaign_seg = st.selectbox("Target Campaign Segment:", df["Customer_Segment"].unique().tolist())
            segment_spend = df.loc[df["Customer_Segment"] == target_campaign_seg, "Monetary"]
            
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                offer_cost = st.slider("Cost per Customer Contacted ($)", min_value=5, max_value=150, value=25)
                extra_spend = st.slider("Extra Spend per Converted Customer (%)", min_value=1, max_value=100, value=10, help="How much more a converted customer spends than they already do.")
            with col_s2:
                conversion_rate = st.slider("Expected Conversion (%)", min_value=2, max_value=40, value=15)
                margin = st.slider("Profit Margin (%)", min_value=5, max_value=90, value=40, help="Share of the extra sales left after the cost of the products.")
                
            campaign_cost = len(segment_spend) * offer_cost
            converted_users = int(len(segment_spend) * conversion_rate / 100)
            # Spend these customers already make is not a gain, so only the extra part counts.
            extra_sales = converted_users * segment_spend.mean() * extra_spend / 100
            net_profit = extra_sales * margin / 100 - campaign_cost
            
            col_r1, col_r2 = st.columns(2)
            col_r1.metric("Net Profit or Loss", f"-${-net_profit:,.0f}" if net_profit < 0 else f"${net_profit:,.0f}")
            col_r2.metric("Campaign ROI", f"{net_profit / campaign_cost:.0%}")
            col_r1.metric("Campaign Cost", f"${campaign_cost:,.0f}")
            col_r2.metric("Extra Sales", f"${extra_sales:,.0f}")
            st.caption(
                f"{converted_users:,} of {len(segment_spend):,} customers convert, and each spends {extra_spend}% more than the segment average "
                f"of {segment_spend.mean():,.0f} dollars. The four sliders are assumptions, not measured results."
            )

# -------------------------------------------------------------
# TAB 4: OPTIMIZATION DIAGNOSTICS
# -------------------------------------------------------------
with tab4:
    st.subheader("Clustering Diagnostics")
    # Slow in the browser version, so it runs last: the other tabs are already usable by then.
    with st.spinner("Scoring every number of segments..."):
        k_scores = score_each_k(X_scaled, df["GroundTruthPersona"] if "GroundTruthPersona" in df.columns else None)
    best = k_scores.loc[k_scores["Silhouette"].idxmax()]
    st.write(
        f"These charts are calculated from the selected dataset. Silhouette measures how well separated the segments are (higher is better). "
        f"It is highest at **K = {best['K']:.0f}** ({best['Silhouette']:.3f}). You are using **K = {n_clusters}** ({sil_score:.3f})."
    )
    if is_rfm:
        st.write("The default of five segments was chosen by hand, because it matches five different marketing actions. It is not the silhouette winner on the e-commerce data.")
    
    col_d1, col_d2 = st.columns(2)
    for column, score, title in [(col_d1, "Inertia", "Elbow Curve: Inertia by K"), (col_d2, "Silhouette", "Silhouette Score by K")]:
        fig_k = px.line(k_scores, x="K", y=score, markers=True, title=title, template="plotly_dark", color_discrete_sequence=["#38bdf8"], height=320)
        fig_k.add_vline(x=n_clusters, line_dash="dash", line_color="#f87171", annotation_text=f"Chosen K = {n_clusters}")
        column.plotly_chart(fig_k, width="stretch")
    
    st.dataframe(
        k_scores, width="stretch", hide_index=True,
        column_config={c: st.column_config.NumberColumn(format="%.3f") for c in k_scores.columns.drop(["K", "Inertia"])}
        | {"Inertia": st.column_config.NumberColumn(format="%.0f")}
    )
    if "GroundTruthPersona" in df.columns:
        st.caption(
            "This synthetic dataset was generated from five personas, so the segments can be checked against them. "
            "Agreement is the adjusted Rand index: 1 is a perfect match, 0 is no better than chance."
        )
            
    st.markdown("---")
    col_d3, col_d4 = st.columns(2)
    with col_d3:
        st.markdown("##### 🔎 Odd Records Check (DBSCAN)")
        st.caption("Customers with few similar neighbours at the sidebar settings. Worth a look for data errors. This is not a list of big spenders.")
        st.dataframe(df.loc[df["DBSCAN_Cluster"] == -1, ["CustomerID"] + features + ["Customer_Segment"]], width="stretch", hide_index=True)
    with col_d4:
        st.markdown("##### 🔬 Gaussian Mixture Confidence")
        st.caption("A second model (GMM) groups the same customers in its own way. This shows how sure it is about its own groups, not about the K-Means segments above.")
        fig_hist = px.histogram(df, x="Confidence", nbins=20, title="GMM Confidence by Customer", template="plotly_dark", color_discrete_sequence=["#38bdf8"])
        st.plotly_chart(fig_hist, width="stretch")

st.markdown("---")
st.caption("⚡ MarketMatch-AI | Built with scikit-learn, Plotly and Streamlit")
