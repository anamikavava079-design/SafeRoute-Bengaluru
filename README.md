# SafeRoute Bengaluru

**ML-based safe and optimal route recommendation for women**
DATA301 Machine Learning, Vidyashilp University.
Team: Keshav Sai Kudum (2024UG000218), Chaithra M (2024UG000308), Anamika Edathatta (2024UG000265).

Given a source, a destination, a travel mode and a time of day in Bengaluru, the app shows up to three genuinely different real-road routes, coloured green / yellow / red by safety.

- **Training data:** the City of Chicago crime dataset, the dataset used in the referenced papers.
- **Model inputs:** distances (km) from each location to 14 types of places, plus time of day.
- **Bengaluru safety:** the trained model is applied to every Bengaluru street and combined with our 153 surveyed safe places.

---

## 1. What is in this repository

| Item | Content |
|---|---|
| `app.py` | Streamlit + Folium demo app |
| `src/` | Source code of the full pipeline (see Section 4) |
| `tests/` | Automatic tests of the routing and of the app |
| `data/` | All datasets used (raw downloads, processed table, our mid-review Bengaluru dataset) |
| `outputs/` | Results (CSV), figures, trained models, Bengaluru safety scores |
| `SafeRoute_Phase2.ipynb` | Notebook with all results (already executed) |
| `SafeRoute_Datasets.xlsx` | The datasets in Excel form for viewing |
| `Report/` | Final project report (PDF, 4 pages + cover and references) |
| `Presentation/` | Final presentation (PPTX and PDF) |
| `setup.bat`, `run_app.bat` | One-click setup and start on Windows |
| `Live_Training_Demo.ipynb`, `open_live_notebook.bat` | The same live training and checkpoint benchmark as a Jupyter notebook (already executed), with loss curves and the confusion matrix |
| `live_training_demo.bat` | Live training demo: trains the MLP for 5 epochs, saves the best checkpoint, benchmarks it on unseen test data |
| `outputs/checkpoints/` | Saved best-model checkpoints: `best_XGB.json`, `best_MLP.pt`, `best_1D-CNN.pt` |
| `requirements-app.txt`, `requirements.txt` | Dependencies (app only / full pipeline) |
| `.streamlit/config.toml` | App colour theme |

**Data:** all datasets and the Bengaluru road network are included in this repository.

**Large files (Git LFS):** the trained model and large pickle files (`*.pkl`, including the 185 MB `outputs/transfer_models.pkl`) are stored with [Git LFS](https://git-lfs.com). Install Git LFS once (`git lfs install`) before cloning so these files download in full.

**Trained model checkpoints (Google Drive mirror):** https://drive.google.com/file/d/1QmTT6MRMykTbnFBNWmvPly6sEVawHubm/view?usp=sharing
(The same checkpoint files are also included in this repository at `outputs/checkpoints/`.)

---

## 2. Dependencies

- **Python 3.11 or newer.** Tested with Python 3.11.9 on Windows 11.
- **Libraries** (exact versions are in the requirements files):

| Library | Version | Used for |
|---|---|---|
| pandas | 3.1.1 | Tables |
| numpy | 2.4.6 | Numerics |
| scipy | 1.17.1 | Statistics |
| scikit-learn | 1.9.1 | LR, RF, GroupKFold, BallTree, kernel density |
| xgboost | 3.2.0 | XGBoost |
| torch (CPU) | 2.15.0 | MLP and 1D-CNN |
| osmnx | 2.1.2 | OpenStreetMap road network |
| networkx | 3.6.1 | Dijkstra routing |
| streamlit | 1.67.0 | App |
| folium / streamlit-folium | 1.0.0 / 0.27.4 | Map |
| matplotlib | 3.11.2 | Figures |
| requests | 2.34.2 | Data download |
| jupyter / nbformat / nbconvert | 1.1.1 / 5.11.1 / 7.17.2 | Notebook |

- `requirements-app.txt` installs what the app and the tests need (no PyTorch).
- `requirements.txt` installs everything, including PyTorch, for re-running the training.

---

## 3. How to run

Clone (or download the ZIP) into a short folder path, for example `Downloads\` or `C:\`. Windows limits file paths to 260 characters.

```bash
git lfs install
git clone https://github.com/anamikavava079-design/SafeRoute-Bengaluru.git
```

### 3.1 One-time setup (needs internet, about 5 minutes)

Double-click `setup.bat`, or run it in a terminal inside the project folder:

```bash
.\setup.bat
```

To also install the training libraries (PyTorch), use:

```bash
.\setup.bat full
```

### 3.2 Start the app

Double-click `run_app.bat`, or run:

```bash
.venv\Scripts\streamlit run app.py
```

- The browser opens at http://localhost:8501.
- The first route after starting can take up to about 2 minutes while the road network loads. After that, each change usually takes about 8-20 seconds on a laptop (up to about a minute for long trips).
- The map background needs internet (OpenStreetMap tiles).

### 3.3 Run the automatic tests

Run the route tests:

```bash
.venv\Scripts\python tests\test_routes.py
```

It should end with "32/32 trips passed".

Run the app tests:

```bash
.venv\Scripts\python tests\test_app.py
```

It should end with "16/16 app checks passed".

### 3.4 Live training and best-checkpoint benchmark (code demonstration)

This needs the full install (`setup.bat full`, which adds PyTorch).

- **Train and benchmark (one click):** double-click `live_training_demo.bat`, or run its three steps by hand from the `src` folder:

```bash
cd src
..\.venv\Scripts\python 10_train_checkpoint.py --model MLP --epochs 5 --out ..\outputs\checkpoints\live_MLP.pt
..\.venv\Scripts\python 11_benchmark_checkpoint.py --model MLP --ckpt ..\outputs\checkpoints\live_MLP.pt
..\.venv\Scripts\python 11_benchmark_checkpoint.py --model all
```

- **In Jupyter:** double-click `open_live_notebook.bat` (or run `.venv\Scripts\jupyter notebook Live_Training_Demo.ipynb`), then run the cells in order. Change `MODEL` (`'MLP'` / `'1D-CNN'`) or `EPOCHS` in the training cell and re-run it.
- **If Jupyter says "No module named 'torch'"**, it is using another Python. Register the project's Python once, then choose *Kernel -> Change kernel -> SafeRoute (.venv)*:

```bash
.venv\Scripts\python -m ipykernel install --user --name saferoute --display-name "SafeRoute (.venv)"
```

- **Unseen test set:** 20 % of Chicago's 2 km x 2 km spatial blocks (fixed, `random_state=42`): 5,388 rows from 38 blocks that are never used for training.
- **Checkpointing:** the MLP / 1D-CNN are saved every time the validation loss improves (10 % of the training rows), so the file always holds the best epoch; early stopping uses patience 8. XGBoost uses early stopping on boosting rounds (30) and is saved as JSON.
- **Stored best checkpoints** (`outputs/checkpoints/`, trained with `10_train_checkpoint.py --model XGB / MLP / 1D-CNN`), benchmarked on the unseen test set by `11_benchmark_checkpoint.py` (`outputs/checkpoint_benchmark.csv`):

| Checkpoint | Accuracy | Macro-F1 | ROC-AUC | Risky recall | Risky precision |
|---|---|---|---|---|---|
| XGBoost (best round 196) | 0.657 | 0.638 | 0.830 | 0.712 | 0.542 |
| MLP (best epoch 18) | 0.630 | 0.606 | 0.814 | 0.775 | 0.484 |
| 1D-CNN (best epoch 20) | 0.624 | 0.599 | 0.807 | 0.759 | 0.462 |

### 3.5 Re-run the full pipeline (optional)

This needs `setup.bat full`. Run the steps from the `src` folder in this order:

```bash
cd src
..\.venv\Scripts\python 01_download.py
..\.venv\Scripts\python 02_features.py
..\.venv\Scripts\python 03_train.py
..\.venv\Scripts\python 04_midreview_distance.py
..\.venv\Scripts\python 05_bengaluru_surface.py
..\.venv\Scripts\python 06_tune.py
..\.venv\Scripts\python 07_experiments.py
..\.venv\Scripts\python 08_objective_experiment.py
..\.venv\Scripts\python 09_loss_curves.py
..\.venv\Scripts\python 10_train_checkpoint.py --model XGB
..\.venv\Scripts\python 10_train_checkpoint.py --model MLP
..\.venv\Scripts\python 10_train_checkpoint.py --model 1D-CNN
..\.venv\Scripts\python 11_benchmark_checkpoint.py --model all
```

- `01_download.py` downloads fresh data. All downloaded data is already in `data/raw/`, so this step can be skipped.
- `03_train.py` takes about 20 minutes on a laptop CPU.

---

## 4. Modules

| File | What it does |
|---|---|
| `src/common.py` | Shared paths, the 14 place types, distance features (haversine via BallTree) and time features |
| `src/models.py` | Model definitions: LR, RF and XGBoost (scikit-learn / xgboost), and MLP and 1D-CNN (PyTorch) with class weights, early stopping, per-epoch loss/accuracy history and checkpoint save / load |
| `src/01_download.py` | Downloads Chicago crimes 2023-24 (women-safety types, non-domestic, with latitude/longitude) and OpenStreetMap places for Chicago and Bengaluru |
| `src/02_features.py` | Builds the Chicago modelling table: 500 m grid x six 4-hour slots x weekday/weekend. Features: distances, ring counts, time, location, 2023 history (incl. kernel density). Target: 2024 Safe / Moderate / Risky |
| `src/03_train.py` | Trains and compares LR, RF, XGBoost, MLP and 1D-CNN on six feature sets with 5-fold spatial GroupKFold; saves results, figures and the transfer model |
| `src/04_midreview_distance.py` | The same comparison on our mid-review Bengaluru dataset (one-hot categories vs distances) |
| `src/05_bengaluru_surface.py` | Scores every Bengaluru street point and 500 m cell for each time slot, combining the transfer model with the 153 surveyed places |
| `src/06_tune.py` | Grid search inside spatial GroupKFold, and a Risky-class threshold (Risky recall >= 0.75) |
| `src/07_experiments.py` | Routing experiments: demo trip, effect of beta over 60 trips, kernel bandwidth h, ML-only vs combined score |
| `src/08_objective_experiment.py` | Checks the objective: green route vs shortest over 30 trips with a 20 % detour limit |
| `src/09_loss_curves.py` | Learning curves of the MLP and 1D-CNN: training/validation loss and validation accuracy per epoch, with the early-stopping epoch |
| `src/10_train_checkpoint.py` | Live training of MLP / 1D-CNN / XGBoost on the training blocks with per-epoch output; saves the best checkpoint |
| `src/11_benchmark_checkpoint.py` | Loads a saved checkpoint (no retraining) and reports accuracy, macro-F1, ROC-AUC, Risky recall / precision and the confusion matrix on the unseen test blocks |
| `src/routing.py` | Bengaluru road graph (OSMnx), street risk, Dijkstra with a beta trade-off, detour limit, distinct-route selection and ranking |
| `src/report_figures.py` | Extra figures (pipeline, Chicago overview, demo routes, objective chart) |
| `src/build_live_notebook.py` | Builds `Live_Training_Demo.ipynb` |
| `src/build_notebook.py` | Builds `SafeRoute_Phase2.ipynb` from the saved outputs |
| `src/export_excel.py` | Builds `SafeRoute_Datasets.xlsx` |
| `src/findings.md` | Written conclusions used in the notebook |
| `app.py` | The demo app: inputs, three coloured routes, route cards and table, risk heat-map, surveyed places |
| `tests/test_routes.py` | Every place in the app as source and destination, across modes, slots, day types, detour limits and ranking rules; checks 9 rules per result |
| `tests/test_app.py` | Drives the real app and changes every control |

---

## 5. Data

- **Chicago crimes:** City of Chicago Data Portal, "Crimes - 2001 to Present" (ID ijzp-q8t2). 99,661 non-domestic incidents against women in 2023-24, each with latitude and longitude. File: `data/raw/chicago_crimes_2023_2024.csv`.
- **Places:** OpenStreetMap via the Overpass API, for Chicago and Bengaluru. Files: `data/raw/osm_*.json`.
- **Road network:** Bengaluru road network from OpenStreetMap (OSMnx), 178,907 junctions and 449,352 road segments. File: `data/raw/bengaluru_drive.pkl`.
- **Mid-review dataset:** our team-compiled safe places data, 153 places x 5 hours x weekday/weekend = 1,530 rows. File: `data/bengaluru_safe_places_midreview.csv`.

---

## 6. Main results

| Result | Value |
|---|---|
| Best model (Chicago, full features) | XGBoost: macro-F1 0.626, ROC-AUC 0.814 |
| Highest Risky recall | MLP: 0.743 |
| Learning curves (fold 1) | Best epoch 13 (MLP) and 16 (1D-CNN); validation loss flattens after about 4 epochs |
| 0/1 flags vs distances (place features only) | XGBoost ROC-AUC 0.705 -> 0.746, and 0.777 with ring counts |
| Objective check (20 % detour limit, ranking by total exposure) | 1.6-2.7 % less total exposure for about 2 % extra distance |
| Best checkpoints on unseen test blocks | XGBoost macro-F1 0.638, ROC-AUC 0.830; MLP Risky recall 0.775 |
| Tests | 32/32 route trips and 16/16 app checks pass |
