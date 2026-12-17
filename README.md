# California Home Price Prediction

Predicting the sale price of **any California single-family home, listed or not**, using CRMLS sold listings.
Built during the IDX Exchange Data Science Internship (Fall 2026, Team DS71).

**Final model:** XGBoost · **Typical error (MdAPE): 7.7%** · **R²: 0.89** · **85% of homes within 20% of the real price** (April 2026 test month)

---

## Results at a glance

| Model | MdAPE | MAPE | R² | Within 20% |
|---|---|---|---|---|
| Linear regression (baseline) | 11.4% | 15.2% | 0.82 | 74% |
| Random forest | 8.3% | 12.1% | 0.87 | 83% |
| LightGBM | 7.8% | 11.3% | 0.90 | 85% |
| **XGBoost (final)** | **7.7%** | **11.2%** | **0.89** | **85%** |

All models use the same features and were tested once on April 2026, a month never used for training or tuning.
XGBoost also won a backtest on February, March and April (7.6–7.9% each month).

---

## Step by step

### Step 1: Explore the data (`01_exploration.ipynb`)
- 10 months of CRMLS sold listings (July 2025 – April 2026), 215,050 sales
- Kept residential single-family homes only: 107,748 sales
- Sale prices are heavily right-skewed: most homes sell under $1.5M, with a long tail up to ~$9M

### Step 2: Clean the data (`02_preprocessing.ipynb`)
- Removed records that can't be real: dates out of order, duplicate listings and sales, no living area, non-California counties
- Only **332 rows removed (0.3%)**, leaving **107,416 homes**. Every step is logged in `cleaning_log.csv`
- Impossible single values (0 bedrooms, year built 1801, broken lot sizes) were set to missing instead of deleting the whole sale
- Missing values are filled with the training median plus a "was missing" flag
- **Investigated before deleting:** missing lot sizes were concentrated in San Diego County (16% vs. 2% overall) and came from one agent association. A "15% inconsistency" between lot acres and square feet turned out to be rounding (99.8% match within 1%).

### Step 3: Prevent leakage
The model has to work for homes that aren't for sale, so it only uses facts about the home itself.

| Never used as features | Why |
|---|---|
| List price, original list price | Doesn't exist for unlisted homes |
| Days on market, listing/contract dates | Only exist once a home is listed |
| Price per sq ft from the home's own sale | Computed from the answer |
| Agent and office fields, MLS area | Not about the house, or missing in most of Northern California |

### Step 4: Split by time
- **Train:** 7 months (Sep 2025 – Mar 2026)
- **Validate:** March 2026, used to choose settings
- **Test:** April 2026, used once at the end
- The 7-month window was chosen by testing 1–8 months on March. Error flattened after ~5 months.
- Extreme prices (top and bottom 0.5% of price and price per sq ft) are trimmed using cutoffs learned from training data only.

### Step 5: Baseline model (`03_baseline_model.ipynb`)
- Linear regression on **log(price)**, with log living area and lot size
- Log transforms fixed exploding predictions for very large homes (R² went from −0.4 to 0.81)
- Baseline: **MdAPE 11.7%, R² 0.81**

### Step 6: Tree models (`04_model_comparison.ipynb`)
- Decision tree: 10.5% · Random forest: **8.3%**
- Location dominates: ZIP code, city and coordinates make up ~¾ of feature importance

### Step 7: Feature engineering (`04b_feature_engineering.ipynb`)
- Matched every home to its **elementary and high school district** with a spatial join on the CA School District Areas 2024–25 boundaries (99.8% matched)
- Fixed 11 longitudes with a missing minus sign and 14 impossible coordinates along the way
- School districts improved the random forest in all 3 backtest months. Property age and bed/bath ratio added nothing.

### Step 8: Gradient boosting (`05_advanced_models.ipynb`)
- Tuned XGBoost, LightGBM and HistGradientBoosting on March (depth, learning rate, number of trees)
- **XGBoost** had the lowest validation and test error, and beat the others in every backtest month
- Saved as `best_model.joblib`: full pipeline, outlier cutoffs and feature list

### Step 9: Evaluation (`06_evaluation.ipynb`)
- **Overall:** MdAPE 7.7%, MAE $156K, 60% of homes within 10%, 85% within 20%
- **By price:** best on mid-priced homes ($575K–$800K: 6.0%); worst on the top 20% ($1.66M+: 11.9%, priced ~8% too low)
- **By county:** best in Riverside (6.3%) and San Bernardino (6.6%); hardest in Alameda (11.6%), since Bay Area homes are underrepresented in CRMLS
- Biggest misses are mostly unusual low-priced sales in expensive areas, likely not normal market sales

---

## Repo structure

```
notebooks/
  01_exploration.ipynb          # Step 1
  02_preprocessing.ipynb        # Steps 2–4
  03_baseline_model.ipynb       # Step 5
  04_model_comparison.ipynb     # Step 6
  04b_feature_engineering.ipynb # Step 7
  05_advanced_models.ipynb      # Step 8
  06_evaluation.ipynb           # Step 9
cleaning_log.csv                # rows removed at each cleaning step
baseline_results.csv            # Step 5 results
model_comparison.csv            # Step 6 results
feature_comparison.csv          # Step 7 results
advanced_model_results.csv      # Step 8 results
metrics_summary.csv             # Step 9 results
```

## Running it

The CRMLS data isn't included in this repo (it's licensed MLS data).
With access, put the monthly `CRMLSSold*.csv` files in the project folder and run the notebooks in order.

Built with Python 3.12, pandas, scikit-learn, XGBoost, LightGBM and geopandas.

## Limitations
- Luxury homes are underestimated by ~8%, since there are few of them to learn from
- Non-market sales (family transfers, partial interests) can't be identified from the available fields
- CRMLS is mainly Southern California, so Bay Area accuracy is lower

## Next steps
- A Streamlit app where users enter a home's details and get an estimated price from the saved model
- Features that capture luxury value (views, lot quality) to reduce the underestimate on expensive homes

---

**Author:** Shourya Kulkarni · UC San Diego