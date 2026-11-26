"""Builds Live_Training_Demo.ipynb: live training, best checkpoint, benchmark on unseen data.

Run from the project folder:  .venv\\Scripts\\python src\\build_live_notebook.py
Then open it:                 .venv\\Scripts\\jupyter notebook Live_Training_Demo.ipynb
"""
import nbformat as nbf

from common import ROOT

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("""# SafeRoute Bengaluru - live training and best-checkpoint benchmark

1. Split Chicago into a **training part** and a fixed **unseen test part**: 20 % of the 2 km x 2 km spatial blocks, never used for training.
2. **Train live** (MLP or 1D-CNN) for a few epochs. After every epoch the validation loss is checked, and the weights are saved as a **checkpoint** whenever it improves, so the file always holds the best epoch.
3. **Load the checkpoint** (no retraining) and **benchmark** it on the unseen test blocks.
4. Benchmark the **stored best checkpoints** of XGBoost, MLP and 1D-CNN.

The same code is in `src/10_train_checkpoint.py` and `src/11_benchmark_checkpoint.py`."""),
    code("""import sys, importlib
sys.path.insert(0, 'src')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from models import TorchModel
train = importlib.import_module('03_train')            # data loading, feature columns, metrics
ck    = importlib.import_module('10_train_checkpoint') # fixed train / unseen-test split
bench = importlib.import_module('11_benchmark_checkpoint')
%matplotlib inline

df = train.load()
tr, te = ck.holdout_split(df)
Xd, Xs, y, sshape = ck.arrays(df)                       # 'full' feature set (Table 2 of the report)
print(f"training rows: {len(tr):,} | unseen test rows: {len(te):,} "
      f"from {df.block.iloc[te].nunique()} spatial blocks never used for training")"""),
    md("## 1. Live training (change `MODEL` or `EPOCHS` and re-run this cell)"),
    code("""MODEL  = 'MLP'      # 'MLP' or '1D-CNN'
EPOCHS = 5          # a few epochs for the live demo
CKPT   = f'outputs/checkpoints/live_{MODEL}.pt'

m = TorchModel('MLP' if MODEL == 'MLP' else 'CNN', 'clf', seq_shape=sshape, epochs=EPOCHS)
m.fit(Xd[tr], y[tr], Xs[tr], checkpoint=CKPT, verbose=True)
print(f"best epoch {m.best_epoch} of {len(m.history['val_loss'])} -> checkpoint saved to {CKPT}")"""),
    code("""h = m.history
ep = np.arange(1, len(h['train_loss']) + 1)
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(ep, h['train_loss'], 'o-', label='training loss')
ax.plot(ep, h['val_loss'], 'o-', label='validation loss')
ax.axvline(m.best_epoch, ls='--', color='grey', label='best epoch (checkpoint)')
ax2 = ax.twinx(); ax2.plot(ep, h['val_acc'], 's-', color='green', label='validation accuracy')
ax.set_xlabel('epoch'); ax.set_ylabel('class-weighted cross-entropy'); ax2.set_ylabel('validation accuracy')
ax.legend(loc='upper center'); ax2.legend(loc='upper right'); plt.title(f'{MODEL}: live training'); plt.show()"""),
    md("## 2. Load the checkpoint and benchmark it on the unseen test blocks"),
    code("""best = TorchModel.load(CKPT)                     # rebuilt from the file, no retraining
proba = best.predict_proba(Xd[te], Xs[te])
display(pd.Series(train.clf_metrics(y[te], proba)).round(3).to_frame(f'{MODEL} checkpoint (epoch {best.best_epoch})'))
ConfusionMatrixDisplay.from_predictions(y[te], proba.argmax(1), display_labels=train.CLASSES,
                                        normalize='true', values_format='.2f', cmap='Blues')
plt.title('Unseen test blocks - rows normalised'); plt.show()"""),
    md("## 3. Stored best checkpoints (trained with `src/10_train_checkpoint.py`) on the same unseen test blocks"),
    code("""rows = []
for name in ['XGB', 'MLP', '1D-CNN']:
    p, info = bench.load_and_predict(name, str(ck.default_path(name)), Xd[te], Xs[te])
    rows.append({'Model': name, 'checkpoint': info, **train.clf_metrics(y[te], p)})
pd.DataFrame(rows).set_index('Model')[['checkpoint', 'Accuracy', 'F1 (macro)', 'ROC-AUC (macro OvR)',
                                        'Risky recall', 'Risky precision']].round(3)"""),
]
nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, ROOT / "Live_Training_Demo.ipynb")
print("notebook written")
