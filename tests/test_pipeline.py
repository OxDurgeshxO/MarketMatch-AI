import json
import os
import joblib
import pytest
import pandas as pd
import numpy as np
from sklearn.metrics import adjusted_rand_score, silhouette_score
from streamlit.testing.v1 import AppTest

RFM_DATASET = "E-Commerce RFM (4,000 Customers)"
MALL_DATASET = "Classic Mall Benchmark (200 Customers)"


def run_app(dataset=RFM_DATASET):
    app = AppTest.from_file("../app.py", default_timeout=120).run()
    if dataset != RFM_DATASET:
        app.sidebar.selectbox[0].set_value(dataset).run()
    assert not app.exception
    return app


def upload(csv_text):
    app = run_app("Custom CSV Upload")
    app.sidebar.file_uploader[0].set_value(("customers.csv", csv_text.encode(), "text/csv")).run()
    assert not app.exception
    return app


def k_table(app):
    return next(t.value for t in app.dataframe if "Silhouette" in t.value)


def test_data_files_exist():
    assert os.path.exists("data/ecommerce_rfm_customers.csv"), "RFM dataset missing"
    assert os.path.exists("data/mall_customers_legacy.csv"), "Legacy mall dataset missing"

def test_rfm_dataset_schema():
    df = pd.read_csv("data/ecommerce_rfm_customers.csv")
    assert not df.empty, "Dataset should not be empty"
    # Check key columns
    expected_cols = ["CustomerID", "Recency", "Frequency", "Monetary"]
    for col in expected_cols:
        assert any(col.lower() in c.lower() for c in df.columns), f"Missing column {col}"

def test_saved_segments_reproduce_published_scores():
    df = pd.read_csv("data/ecommerce_rfm_customers.csv")
    with open("models/segment_metadata.json", encoding="utf-8") as f:
        published = json.load(f)
    scaled = joblib.load("models/scaler_rfm.joblib").transform(np.log1p(df[["Recency", "Frequency", "Monetary"]]))
    segments = joblib.load("models/kmeans_rfm_pipeline.joblib").predict(scaled)

    assert silhouette_score(scaled, segments) == pytest.approx(published["silhouette_score"], abs=1e-3)
    assert adjusted_rand_score(df["GroundTruthPersona"], segments) == pytest.approx(published["adjusted_rand_index"], abs=1e-3)
    recovered = pd.crosstab(segments, df["GroundTruthPersona"]).max(axis=1).sum() / len(df)
    assert recovered == pytest.approx(published["personas_recovered"], abs=1e-3)
    assert recovered > 0.9


def test_each_segment_gets_its_own_advice():
    app = run_app()
    advice = [b.value for kind in (app.info, app.success, app.warning, app.error, app.caption) for b in kind if b.value.startswith("**")]
    assert len(advice) == 5
    assert len({text.split(":** ")[1] for text in advice}) == 5
    assert "Welcome incentives" in next(text for text in advice if "Potential Loyalists" in text)


def test_roi_counts_only_extra_profit():
    app = run_app()
    champions = "👑 Champions (Whales)"
    next(s for s in app.selectbox if s.label == "Target Campaign Segment:").set_value(champions).run()
    metrics = {m.label: m.value for m in app.metric}
    # 585 customers x $25; 15% convert; 10% extra on $6,982 average spend; 40% margin
    assert metrics["Campaign Cost"] == "$14,625"
    assert metrics["Net Profit or Loss"] == f"${87 * 6982.17 * 0.10 * 0.40 - 14625:,.0f}"

    next(s for s in app.slider if s.label.startswith("Extra Spend")).set_value(1).run()
    assert {m.label: m.value for m in app.metric}["Net Profit or Loss"].startswith("-$")
    assert not any("<span style" in m.value for m in app.markdown)


def test_diagnostics_follow_the_dataset():
    rfm, mall = run_app(), run_app(MALL_DATASET)
    assert k_table(rfm).set_index("K")["Silhouette"].idxmax() == 3
    assert not np.allclose(k_table(rfm)["Silhouette"], k_table(mall)["Silhouette"])
    assert not any(s.label == "Target Campaign Segment:" for s in mall.selectbox)


@pytest.mark.parametrize("csv_text, message", [
    ("Name,Price,Rating\nA,1,2\nB,3,4\n", "missing 4 required column(s): CustomerID, Recency, Frequency, Monetary"),
    ("", "could not be read"),
    ("CustomerID,Recency,Frequency,Monetary\n1,5,2,100\n2,x,2,-5\n", "too few usable customers (1)"),
])
def test_bad_upload_gets_a_clear_message(csv_text, message):
    app = upload(csv_text)
    assert message in app.error[0].value


def test_good_upload_skips_bad_rows():
    sample = pd.read_csv("data/ecommerce_rfm_customers.csv")[["CustomerID", "Recency", "Frequency", "Monetary"]].head(100)
    csv_text = sample.to_csv(index=False) + "9001,,3,50\n9002,5,3,-50\n"
    app = upload(csv_text)
    assert "Skipped 2 row(s)" in app.warning[0].value
    assert any('<div class="metric-val">100</div>' in m.value for m in app.markdown)


def test_saved_lookalike_model_separates_small_and_large_spenders():
    """Customers 1556 ($10,234) and 2404 ($1,670) used to count as a 100% match."""
    df = pd.read_csv("data/ecommerce_rfm_customers.csv").set_index("CustomerID")
    scaler = joblib.load("models/scaler_rec.joblib")
    model = joblib.load("models/nn_lookalike_model.joblib")
    features = joblib.load("models/feature_cols.joblib")

    large, small = df.loc[1556], df.loc[2404]
    assert large["Monetary"] > 5 * small["Monetary"]

    scaled = scaler.transform(np.log1p(df[features]))
    distances, rows = model.kneighbors(scaled[[df.index.get_loc(1556)]], n_neighbors=len(df))
    distance_to = dict(zip(df.index[rows[0]], distances[0]))
    assert distance_to[1556] == pytest.approx(0, abs=1e-6)
    assert distance_to[2404] > 1  # more than one standard deviation apart


@pytest.mark.parametrize("dataset, diff_columns", [
    ("E-Commerce RFM (4,000 Customers)", {"Frequency": "Orders difference", "Monetary": "Spend difference ($)"}),
    ("Classic Mall Benchmark (200 Customers)", {"Income": "Income difference", "Score": "Score difference"}),
])
def test_app_shows_real_differences_for_lookalikes(dataset, diff_columns):
    app = AppTest.from_file("../app.py", default_timeout=120).run()
    app.sidebar.selectbox[0].set_value(dataset).run()
    assert not app.exception

    matches = next(t.value for t in app.dataframe if "Customer_Segment" in t.value and "CustomerID" in t.value)
    selected_id = next(s.value for s in app.selectbox if s.label == "Select Benchmark CustomerID:")
    assert len(matches) == 5
    assert selected_id not in matches["CustomerID"].tolist()
    assert not any("similarity" in c.lower() for c in matches.columns)
    for feature, label in diff_columns.items():
        # value minus difference gives back the selected customer's own value on every row
        assert (matches[feature] - matches[label]).round(2).nunique() == 1

    if "Monetary" in matches:
        spend = matches["Monetary"]
        target = (spend - matches["Spend difference ($)"]).iloc[0]
        assert spend.between(target / 2, target * 2).all()
