import os
import joblib
import pytest
import pandas as pd
import numpy as np
from streamlit.testing.v1 import AppTest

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

def test_model_files_exist():
    assert os.path.exists("models/kmeans_rfm_pipeline.joblib") or os.path.exists("models/scaler_rfm.joblib"), "Model artifact missing"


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
