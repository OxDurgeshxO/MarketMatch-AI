# ⚡ MarketMatch-AI: Customer Segmentation Studio

[![ML Pipeline CI](https://github.com/OxDurgeshxO/MarketMatch-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/OxDurgeshxO/MarketMatch-AI/actions)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)


[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://marketmatch-ai.durgeshdsinha.workers.dev/)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E?logo=scikit-learn&logoColor=white)
![Plotly 3D](https://img.shields.io/badge/Visualization-Plotly%203D-3F4F75?logo=plotly&logoColor=white)
![RFM Analytics](https://img.shields.io/badge/Domain-RFM%20Analytics-green)
![Profiles](https://img.shields.io/badge/Dataset-4%2C000%20Customers-blue)

> **A Streamlit app that groups customers by how recently, how often and how much they buy, finds similar customers, and estimates whether a campaign would pay for itself. It runs in the browser on synthetic data.**

---

## 🌐 Live Interactive Studio
👉 **[Open MarketMatch-AI Dashboard](https://marketmatch-ai.durgeshdsinha.workers.dev/)**

<p align="center">
  <img src="outputs/RFM_Customer_Segments_3D.png" alt="MarketMatch-AI 3D Customer Segmentation" width="85%" />
</p>

---

## 📌 Overview

- **Segments (K-Means)**: groups customers on log-scaled Recency, Frequency and Monetary (RFM) values. You can change the number of segments.
- **Lookalike finder**: lists the customers closest to one you pick, with the difference in orders and spend.
- **CSV export**: downloads one segment, or everyone. The built-in data has customer numbers and scores only, with no contact details.
- **Campaign ROI simulator**: counts only the *extra* sales a campaign brings in, after product cost. It can show a loss. All four inputs are assumptions you set.
- **Your own data**: upload a CSV with `CustomerID`, `Recency`, `Frequency` and `Monetary` (20 to 5,000 customers).
- **Diagnostics**: elbow and silhouette charts for the selected dataset, a Gaussian mixture confidence chart, and an odd records check (DBSCAN).

## 📐 Why five segments?

Five was **chosen by hand**, because it matches five different marketing actions. The silhouette score, which measures how well separated the groups are, prefers three:

| K | 2 | 3 | 4 | 5 (used) | 6 | 7 | 8 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Silhouette | 0.470 | **0.550** | 0.546 | 0.507 | 0.496 | 0.448 | 0.427 |

The data is synthetic and records which of five personas generated each customer, so the result can be checked. With K = 5, **96.0%** of customers land in the segment that matches their persona (adjusted Rand index 0.90, where 1 is perfect). The data was built from five groups, so expect weaker results on real customers.

DBSCAN does not create segments here. At the default settings it puts almost everyone in one group and flags 5 of 4,000 customers with few similar neighbours. That is useful for spotting odd records, not for finding big spenders.

---

## 🏗️ Architecture & Pipeline Flow

```
     4,000 E-Commerce Customer Records
                     │
                     ▼
┌─────────────────────────────────────────┐
│     RFM Feature Transformation Engine   │
│  np.log1p (Recency, Frequency, Spend)   │
│            + StandardScaler             │
└────────────────────┬────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────┐
│       Models                            │
│   • K-Means Segments (K=5 by hand)      │
│   • Gaussian Mixture (GMM) Confidence   │
│   • DBSCAN Odd Records Check            │
│   • Nearest Neighbours (Lookalikes)     │
└────────────────────┬────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────┐
│   Serialized Artifacts & Diagnostics    │
│   .joblib Pipelines + Plotly Dashboards │
└────────────────────┬────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                        Streamlit App                        │
│  [1] Interactive 3D Segment Chart                           │
│  [2] Lookalike Finder & Segment CSV Export                  │
│  [3] Revenue Share & Campaign ROI Simulator                 │
│  [4] Diagnostics (Elbow, Silhouette, GMM, Odd Records)      │
└─────────────────────────────────────────────────────────────┘
```

---

## 🏷️ Customer Personas & Marketing Playbooks

| Segment Persona | Recency | Frequency | Annual Spend | Strategic Marketing Playbook |
| :--- | :---: | :---: | :---: | :--- |
| **👑 Champions (Whales)** | $\le 15$ days | $\ge 25$ orders | $\$6,000+$ | VIP concierge, early collection access, exclusive perks |
| **⭐ Loyal Regulars** | $30 - 60$ days | $10 - 20$ orders | $\$2,000 - \$4,000$ | Loyalty rewards, subscription tiers, product bundles |
| **🌱 Potential Loyalists** | $\le 20$ days | $1 - 4$ orders | $\$300 - \$800$ | Welcome email sequence, category onboarding discounts |
| **⚠️ At-Risk Customers** | $90 - 180$ days | $6 - 15$ orders | $\$1,200 - \$3,000$ | Reactivation coupons, personalized win-back outreach |
| **💤 Hibernating / Lost** | $\ge 200$ days | $1 - 2$ orders | $\le \$200$ | Clearance announcements, low-cost re-engagement surveys |

---

## 🚀 Quickstart & Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com/OxDurgeshxO/MarketMatch-AI.git
cd MarketMatch-AI
```

### 2. Setup Virtual Environment & Dependencies
```bash
python -m venv .venv

# On Windows
.\.venv\Scripts\activate
# On macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run Pipeline & Launch Studio
```bash
# Execute segmentation pipeline and serialize models
python mall_customers_pipeline.py

# Launch interactive Streamlit application
streamlit run app.py
```

---

## 📂 Repository Structure

```
MarketMatch-AI/
├── data/
│   ├── ecommerce_rfm_customers.csv       # 4,000-record e-commerce dataset
│   └── mall_customers_legacy.csv         # Cleaned legacy 200-row benchmark
├── app.py                                # Streamlit app (4 tabs)
├── mall_customers_pipeline.py            # Complete unsupervised ML pipeline
├── models/
│   ├── kmeans_rfm_pipeline.joblib        # Fitted K-Means model
│   ├── gmm_rfm_model.joblib              # Fitted Gaussian Mixture Model
│   ├── nn_lookalike_model.joblib         # Nearest Neighbors lookalike engine
│   ├── scaler_rfm.joblib                 # Feature scaling pipeline
│   └── segment_metadata.json             # Segment summary metadata
├── outputs/
│   ├── MarketMatch_Dashboard.html        # Standalone portable Plotly dashboard
│   ├── RFM_Customer_Segments_3D.png      # 3D cluster visualization
│   ├── Elbow_Method.png                  # Inertia curve
│   ├── Silhouette_Score.png              # Silhouette coefficient curve
│   ├── DBSCAN_Clusters.png               # Odd records check
│   └── Ecommerce_Customers_Segmented.csv # Fully labeled dataset export
├── index.html                            # Runs app.py in the browser (Cloudflare site)
├── requirements.txt                      # Project dependencies
└── README.md                             # Documentation
```

---

## 📚 Dataset Attribution & Provenance

MarketMatch-AI bundles two self-contained datasets under `data/`:

| Dataset | Records & Schema | Provenance & Notes |
| :--- | :--- | :--- |
| **`data/ecommerce_rfm_customers.csv`** | 4,000 rows, 8 columns (`CustomerID`, `Recency`, `Frequency`, `Monetary`, `AOV`, `TenureDays`, `TopCategory`, `GroundTruthPersona`) | **Synthetic e-commerce RFM dataset** created for this project (`CustomerID` `1001`–`5000`, `AOV = round(Monetary / Frequency, 2)`), balanced across 5 behavioral personas (`Loyal Regulars`: 1,000; `At Risk (Needs Attention)`: 900; `Promising New`: 800; `Hibernating / Lost`: 700; `Champions (Whales)`: 600) and 5 retail categories. |
| **`data/mall_customers_legacy.csv`** | 200 rows, 5 columns (`CustomerID`, `Genre`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`) | **Synthetic benchmark dataset** originally generated as `Mall_Customers_Synthetic_Generated.csv` (`random_state=42`) by the initial repository pipeline to mirror the 5-cluster structure and schema of the classic Mall Customers benchmark ([Kaggle reference](https://www.kaggle.com/datasets/samanthajones0492/mall-customers-csv)), rather than redistributed raw third-party records. |

Both bundled CSVs are synthetic demonstration datasets intended for educational, benchmarking, and portfolio analytics use.

---

## 👤 Author
**Durgesh**  
GitHub: [@OxDurgeshxO](https://github.com/OxDurgeshxO)

