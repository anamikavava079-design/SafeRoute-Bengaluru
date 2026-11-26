"""Model zoo: LR, RF, XGBoost (scikit-learn style) and MLP / 1D-CNN (PyTorch).

The two neural nets share one training loop. The 1D-CNN reads each place type as a
channel and slides its kernel along the *distance scale*:
    [nearest distance, count within 250 m, 500 m, 1 km, 2 km]
so it can learn patterns such as "a police station far away but many bars within
500 m". Everything else (lat/lon, time, history) enters through a dense branch.
"""
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from xgboost import XGBClassifier, XGBRegressor

SEED = 42
torch.set_num_threads(8)


def sklearn_model(name: str, task: str, n_classes: int = 3):
    if task == "clf":
        return {
            "LR": make_pipeline(StandardScaler(), LogisticRegression(
                max_iter=3000, class_weight="balanced")),
            "RF": RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                         class_weight="balanced", n_jobs=-1, random_state=SEED),
            "XGB": XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                                 objective="multi:softprob", num_class=n_classes,
                                 eval_metric="mlogloss", random_state=SEED),
        }[name]
    return {
        "LR": make_pipeline(StandardScaler(), LinearRegression()),
        "RF": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=-1,
                                    random_state=SEED),
        "XGB": XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=SEED),
    }[name]


def fit_sklearn(model, X, y, task):
    """Fit; XGBoost gets 'balanced' sample weights (LR and RF use class_weight)."""
    if task == "clf" and isinstance(model, XGBClassifier):
        from sklearn.utils.class_weight import compute_sample_weight
        return model.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    return model.fit(X, y)


# ----------------------------------------------------------------------------- torch
class MLP(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, n_out))

    def forward(self, x_flat, x_seq=None):
        return self.net(x_flat)


class CNN1D(nn.Module):
    """x_seq: (batch, channels = place types, length = distance scales)."""

    def __init__(self, n_channels, seq_len, n_dense, n_out):
        super().__init__()
        k = 2 if seq_len >= 2 else 1
        self.conv = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=k), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=k if seq_len - k + 1 >= k else 1),
            nn.BatchNorm1d(32), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten())
        self.head = nn.Sequential(
            nn.Linear(32 + n_dense, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, n_out))

    def forward(self, x_dense, x_seq):
        return self.head(torch.cat([self.conv(x_seq), x_dense], dim=1))


class TorchModel:
    """Small sklearn-like wrapper with standardisation, class weights and early stopping."""

    def __init__(self, kind, task, n_classes=3, seq_shape=None, epochs=60, lr=1e-3,
                 batch=512, patience=8):
        self.kind, self.task, self.n_classes = kind, task, n_classes
        self.seq_shape = seq_shape          # (channels, length) or None
        self.epochs, self.lr, self.batch, self.patience = epochs, lr, batch, patience

    # x_flat: features for the dense branch; x_seq: flattened sequence features
    def _prep(self, x_flat, x_seq, fit=False):
        if fit:   # a (near-)constant column keeps scale 1, so unseen values cannot explode
            sd = x_flat.std(0)
            self.mu_f, self.sd_f = x_flat.mean(0), np.where(sd < 1e-3, 1.0, sd)
            if x_seq is not None:
                sd = x_seq.std(0)
                self.mu_s, self.sd_s = x_seq.mean(0), np.where(sd < 1e-3, 1.0, sd)
        f = torch.tensor((x_flat - self.mu_f) / self.sd_f, dtype=torch.float32)
        s = None
        if x_seq is not None:
            s = torch.tensor((x_seq - self.mu_s) / self.sd_s, dtype=torch.float32)
            s = s.reshape(-1, *self.seq_shape)
        return f, s

    def fit(self, x_flat, y, x_seq=None, val_frac=0.1, checkpoint=None, verbose=False):
        """checkpoint: file path; the model is saved there every time the validation loss
        improves, so the file always holds the best epoch so far. verbose: print every epoch."""
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        idx = rng.permutation(len(y))
        n_val = int(len(y) * val_frac)
        va, tr = idx[:n_val], idx[n_val:]
        f, s = self._prep(x_flat, x_seq, fit=True)
        n_out = self.n_classes if self.task == "clf" else 1
        if self.kind == "MLP":
            in_dim = f.shape[1] + (0 if s is None else s.shape[1] * s.shape[2])
            self.model = MLP(in_dim, n_out)
            self._concat = s is not None
        else:
            self.model = CNN1D(self.seq_shape[0], self.seq_shape[1], f.shape[1], n_out)
            self._concat = False
        self._dims = (f.shape[1], n_out, None if s is None else int(s.shape[1] * s.shape[2]))
        if self.task == "clf":
            yt = torch.tensor(y, dtype=torch.long)
            counts = np.bincount(y[tr], minlength=self.n_classes)
            w = len(tr) / (self.n_classes * np.maximum(counts, 1))
            loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
        else:
            self.y_mu, self.y_sd = y.mean(), y.std() + 1e-6
            yt = torch.tensor((y - self.y_mu) / self.y_sd, dtype=torch.float32).unsqueeze(1)
            loss_fn = nn.MSELoss()
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        best, best_state, bad = np.inf, None, 0
        # per-epoch learning curves (used for the loss / accuracy plots, src/09_loss_curves.py)
        self.history = {"train_loss": [], "val_loss": [], "val_acc": []}
        for _ in range(self.epochs):
            self.model.train()
            perm = tr[rng.permutation(len(tr))]
            run, nb = 0.0, 0
            for i in range(0, len(perm), self.batch):
                b = perm[i:i + self.batch]
                if len(b) < 2:
                    continue
                opt.zero_grad()
                loss = loss_fn(self._forward(f[b], None if s is None else s[b]), yt[b])
                loss.backward()
                opt.step()
                run, nb = run + loss.item(), nb + 1
            # validation loss on the held-out 10 % decides early stopping
            self.model.eval()
            with torch.no_grad():
                out = self._forward(f[va], None if s is None else s[va])
                vl = loss_fn(out, yt[va]).item()
            self.history["train_loss"].append(run / max(nb, 1))
            self.history["val_loss"].append(vl)
            if self.task == "clf":
                self.history["val_acc"].append((out.argmax(1) == yt[va]).float().mean().item())
            ep = len(self.history["val_loss"])
            improved = vl < best - 1e-4
            if verbose:
                acc = f"  val acc {self.history['val_acc'][-1]:.3f}" if self.task == "clf" else ""
                print(f"  epoch {ep:3d}  train loss {self.history['train_loss'][-1]:.4f}  "
                      f"val loss {vl:.4f}{acc}" + ("  <- best, checkpoint saved" if improved and checkpoint else ""),
                      flush=True)
            if improved:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                if checkpoint:
                    self.save(checkpoint, epoch=ep, val_loss=vl)
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.model.load_state_dict(best_state)      # keep the epoch with the lowest val loss
        self.best_epoch = int(np.argmin(self.history["val_loss"])) + 1
        return self

    # ------------------------------------------------------------ checkpoints
    def save(self, path, epoch=None, val_loss=None):
        """Save weights + everything needed to rebuild the model (scalers, sizes, settings)."""
        torch.save({"kind": self.kind, "task": self.task, "n_classes": self.n_classes,
                    "seq_shape": self.seq_shape, "dims": self._dims, "concat": self._concat,
                    "mu_f": self.mu_f, "sd_f": self.sd_f,
                    "mu_s": getattr(self, "mu_s", None), "sd_s": getattr(self, "sd_s", None),
                    "state_dict": self.model.state_dict(), "epoch": epoch, "val_loss": val_loss,
                    "lr": self.lr, "batch": self.batch, "patience": self.patience}, path)

    @classmethod
    def load(cls, path):
        """Rebuild a TorchModel from a checkpoint written by save()."""
        c = torch.load(path, weights_only=False)
        m = cls(c["kind"], c["task"], c["n_classes"], seq_shape=c["seq_shape"], lr=c["lr"],
                batch=c["batch"], patience=c["patience"])
        n_dense, n_out, n_seq = c["dims"]
        if c["kind"] == "MLP":
            m.model = MLP(n_dense + (n_seq or 0), n_out)
        else:
            m.model = CNN1D(c["seq_shape"][0], c["seq_shape"][1], n_dense, n_out)
        m.model.load_state_dict(c["state_dict"])
        m._concat, m._dims = c["concat"], c["dims"]
        m.mu_f, m.sd_f, m.mu_s, m.sd_s = c["mu_f"], c["sd_f"], c["mu_s"], c["sd_s"]
        m.best_epoch, m.best_val_loss = c["epoch"], c["val_loss"]
        return m

    def _forward(self, f, s):
        if self.kind == "MLP":
            x = f if s is None else torch.cat([f, s.flatten(1)], dim=1)
            return self.model(x)
        return self.model(f, s)

    def _raw(self, x_flat, x_seq=None):
        f, s = self._prep(x_flat, x_seq)
        self.model.eval()
        with torch.no_grad():
            return self._forward(f, s)

    def predict_proba(self, x_flat, x_seq=None):
        return torch.softmax(self._raw(x_flat, x_seq), dim=1).numpy()

    def predict(self, x_flat, x_seq=None):
        out = self._raw(x_flat, x_seq)
        if self.task == "clf":
            return out.argmax(1).numpy()
        return out.squeeze(1).numpy() * self.y_sd + self.y_mu
