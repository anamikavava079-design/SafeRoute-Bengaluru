"""Builds SafeRoute_Phase2.ipynb from the outputs of steps 1-4 (no retraining needed)."""
import nbformat as nbf

from common import ROOT

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
FINDINGS = (ROOT / "src" / "findings.md").read_text(encoding="utf-8")

cells = [
    md("""# SafeRoute Bengaluru - Phase 2 (after mid-review)

**DATA301 Machine Learning, Vidyashilp University**
**Team:** Keshav Sai Kudum, Chaithra M, Anamika Edathatta

The mid-review feedback asked for three changes:
1. Use a dataset that is **common to published research papers**.
2. Use **distances** for the place variables instead of marking them 0/1.
3. Train an **MLP and a 1D-CNN** and compare them with **LR, RF and XGBoost**.

This notebook shows the results. The pipeline lives in `src/` (01 download → 02 features → 03 train → 04 Bengaluru)."""),
    md("""## 1. Research papers and the common dataset

| # | Paper | Dataset | How lat/long is used |
|---|---|---|---|
| 1 | Galbrun, Pelechrinis & Terzi (2016), *Information Systems* 57 - safe paths | Chicago Crimes `ijzp-q8t2` + Philadelphia, Oct 2012 - Sep 2013 | Gaussian KDE of incident coordinates → risk per street |
| 2 | Biswas, Hashem & Cheema (2021), arXiv:2107.14122 - safest nearby neighbour | Chicago `ijzp-q8t2` 2001-2019, Philadelphia, San Francisco | Crimes counted near each road edge → edge safety score |
| 3 | Bose, Raja & Bhatnagar (2026), *Discover AI* 6:1457 - explainable hotspot detection | Chicago *Crimes - 2001 to Present*, Los Angeles, New York | ~1 km² grid cells labelled by incident count; chronological split; LR, RF, XGBoost, MLP compared; ROC-AUC |

**Chosen dataset:** City of Chicago *Crimes - 2001 to Present* (`ijzp-q8t2`). Every incident has latitude and longitude.
No incident-level open data with coordinates exists for Bengaluru. Bengaluru police data on OpenCity is only aggregate counts.
So we train and benchmark on Chicago, then apply the place-based model to Bengaluru."""),
    code("""import pandas as pd, numpy as np, matplotlib.pyplot as plt
from IPython.display import Image, display
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
crimes = pd.read_csv('data/raw/chicago_crimes_2023_2024.csv', parse_dates=['date'])
print(crimes.shape)
crimes.head()"""),
    md("""### 1.1 Women-safety subset used
Seven crime types: criminal sexual assault, sex offense, stalking, kidnapping, robbery, assault and battery.
We keep **non-domestic** incidents only, because routing is about public space.
The years are 2023 (history features) and 2024 (target). Rows without coordinates are dropped, because the city redacts some sexual-offence locations for privacy."""),
    code("""crimes['year'] = crimes.date.dt.year
display(crimes.groupby(['primary_type','year']).size().unstack())
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
s = crimes.sample(20000, random_state=0)
ax[0].scatter(s.longitude, s.latitude, s=1, alpha=0.3); ax[0].set_title('Incident locations (20k sample)')
ax[0].set_xlabel('Longitude'); ax[0].set_ylabel('Latitude')
crimes.date.dt.hour.value_counts().sort_index().plot.bar(ax=ax[1], title='Incidents by hour of day')
plt.tight_layout(); plt.show()"""),
    md("""## 2. From 0/1 flags to distances

The unit of analysis is a **500 m × 500 m grid cell × 4-hour slot × weekday/weekend**: 2,208 cells × 12 = 26,496 rows.
For every cell centre (lat, lon) we compute, from OpenStreetMap:

* the **nearest distance in km** to 11 place types: police, hospital/clinic, metro/train station, bus stop, 24×7 place, pharmacy, fuel station, bar/liquor shop, school/college, park and main road
* **ring counts**: how many of each place type lie within 250 m, 500 m, 1 km and 2 km
* the old-style **0/1 flag** (within 500 m), kept only to measure the difference

The target is the severity-weighted 2024 incident rate (sexual offences, stalking and kidnapping weighted ×3, robbery ×2, assault and battery ×1).
It is labelled **Safe** (zero incidents), **Moderate** (up to the 80th percentile) or **Risky** (top 20 %)."""),
    code("""df = pd.read_csv('data/processed/chicago_model_table.csv')
print(df.shape); print(df.safety_label.value_counts())
cols = ['lat','lon','slot_name','weekend'] + [c for c in df.columns if c.startswith('dist_')] + ['hist_rate_2023','risk_rate_2024','safety_label']
df[cols].head()"""),
    code("""dist_cols = [c for c in df.columns if c.startswith('dist_')]
df[dist_cols].describe().T.round(2)"""),
    md("""## 3. Models and validation

* **LR, RF, XGBoost**: scikit-learn / xgboost, with class weights for the imbalance.
* **MLP**: 128 → 64 units, BatchNorm, dropout 0.2, Adam, early stopping.
* **1D-CNN**: each place type is a channel. The kernel slides along the *distance scale* `[nearest distance, count within 250 m, 500 m, 1 km, 2 km]`, so it learns multi-scale neighbourhood patterns. Time, lat/long and history enter through a dense branch.
* **Validation**: 5-fold `GroupKFold` on 2 km × 2 km spatial blocks, so test cells never border training cells. There is also a temporal gap: features come from 2023 and the target from 2024.

Feature sets compared:

| Set | Place features | Extra |
|---|---|---|
| binary | 0/1 within 500 m | lat/lon + time + 2023 history |
| distance | km to nearest | lat/lon + time + 2023 history |
| full | km + ring counts | lat/lon + time + 2023 history |
| transfer_binary | 0/1 within 500 m | time only |
| transfer_distance | km to nearest | time only |
| transfer | km + ring counts | time only (this is the set used for Bengaluru) |"""),
    code("""res = pd.read_csv('outputs/classification_results.csv')
res.round(3)"""),
    md("### 3.1 Model comparison (full feature set)"),
    code("""display(res[res['Feature set']=='full'].set_index('Model').round(3))
display(Image('outputs/figures/model_comparison.png'))"""),
    md("### 3.2 Review point 2: 0/1 flags vs distances"),
    code("""piv = res.pivot(index='Model', columns='Feature set', values='ROC-AUC (macro OvR)')
display(piv[['binary','distance','full','transfer_binary','transfer_distance','transfer']].round(3))
display(Image('outputs/figures/binary_vs_distance.png'))"""),
    md("### 3.3 ROC (Risky vs rest), confusion matrix and feature importance"),
    code("""display(Image('outputs/figures/roc_risky.png'))
display(Image('outputs/figures/confusion_best.png'))
display(Image('outputs/figures/xgb_importance.png'))"""),
    md("""### 3.4 Learning curves of the MLP and 1D-CNN (loss and accuracy per epoch)
Fold 1 of the same spatial CV, full features (`src/09_loss_curves.py`). Training loss keeps falling while validation loss flattens after about 4 epochs; early stopping keeps the epoch with the lowest validation loss."""),
    code("""display(pd.read_csv('outputs/loss_curves_summary.csv').round(3))
display(Image('outputs/figures/loss_curves.png'))"""),
    md("### 3.5 Regression: predicting log(1 + 2024 incident rate)"),
    code("""pd.read_csv('outputs/regression_results.csv').round(3)"""),
    md("""## 4. Review point 2 on our own mid-review dataset

The 10 one-hot place-category columns (women police station, police station, government and private hospital, metro, mall, 24×7 pharmacy, bank/ATM, fire station, safety island) are replaced by the distance in km from each place to the nearest place of each type (OpenStreetMap Bengaluru).
Same five models, same 5-fold GroupKFold by place as the mid-review."""),
    code("""mc = pd.read_csv('outputs/midreview_classification_results.csv')
display(mc.pivot(index='Model', columns='Features', values='F1 (macro)').round(3))
display(pd.read_csv('outputs/midreview_regression_results.csv').pivot(index='Model', columns='Features', values='R2').round(3))
display(Image('outputs/figures/midreview_onehot_vs_distance.png'))
pd.read_csv('data/processed/midreview_place_distances.csv').filter(regex='place_id|latitude|longitude|^dist_').head()"""),
    md("""## 5. Tuning (mid-review experiments 1 and 2)

* Grid search runs inside the same spatial GroupKFold.
* The Risky threshold τ is then chosen to keep Risky recall ≥ 0.75 while maximising Risky precision."""),
    code("""display(pd.read_csv('outputs/tuned_results.csv').round(3))
pd.read_csv('outputs/threshold_results.csv').round(3)"""),
    md("""## 6. Bengaluru safety surface

$S(x,t) = C\\cdot\\text{kernel}(x,t) + (1-C)\\cdot ML^*(x,t)$

* **ML\\***: the Chicago-trained *transfer* model (distances, ring counts and time), applied to Bengaluru OpenStreetMap.
  - Raw Chicago counts drop at night only because fewer people are out.
  - So the model is used to rank streets within a time slot (z-score).
  - The level and spread at each slot come from our survey of 153 places.
* **kernel**: Gaussian (h = 0.6 km) average of the mid-review safety scores of nearby surveyed places, as in our mid-review.
* **C**: coverage weight, equal to 1 − exp(−Σ kernel weights).
* **Street level**: every road segment is scored at its own location, which gives 45,940 street points."""),
    code("""surf = pd.read_csv('outputs/bengaluru_safety_surface.csv')
display(surf.groupby('slot_name')[['ml_safety','ml_anchored','safety']].mean().round(1))
display(surf[surf.weekend==0].groupby('slot_name').band.value_counts(normalize=True).unstack().round(3))
display(pd.read_csv('outputs/bengaluru_agreement.csv').round(3))
display(Image('outputs/figures/bengaluru_safety_surface.png'))"""),
    md("""## 7. Routing on the real Bengaluru road graph

* **Road network**: OSMnx drive network, 178,907 junctions and 449,352 road segments.
* **Edge cost**: $w(e) = \\ell(e)\\,(1 + \\beta\\,c(e))$, where $c(e)$ is the street's relative risk at that hour (0 for the safest 10 % of streets, 1 for the riskiest 10 %).
* **Route safety**: $100\\,(1 - \\sum \\ell r / \\sum \\ell)$, with $r = 1 - S/100$."""),
    code("""display(pd.read_csv('outputs/demo_majestic_koramangala.csv'))
display(pd.read_csv('outputs/tradeoff_summary.csv'))
display(Image('outputs/figures/tradeoff.png'))
display(pd.read_csv('outputs/h_sensitivity.csv'))
pd.read_csv('outputs/surface_comparison.csv')"""),
    md("""### Demo app
`streamlit run app.py` opens the app.
* **Inputs**: source, destination, travel mode, hour and weekday/weekend.
* **Output**: three routes on the map, green / yellow / red, with distance, time and safety.
* **Warning**: shown if every route is Risky."""),
    md(FINDINGS),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, ROOT / "SafeRoute_Phase2.ipynb")
print("notebook written")
