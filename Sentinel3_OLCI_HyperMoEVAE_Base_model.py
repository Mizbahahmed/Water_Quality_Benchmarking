
# ============================================================================
# MOE-VAE V1 | SENTINEL-3 OLCI | SINGLE-MODEL EXPERIMENTS
# Multispectral adaptation of the original Hyper-MoE-VAE V1 code.
# Four tasks: Chla, TSS, aCDOM440, Joint_PartialLabels
# Nested HPO, site-grouped 5-fold CV, LORO and independent testing
# ============================================================================

from pathlib import Path
import os, json, random, hashlib, warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import optuna

from scipy.stats import linregress
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt


# ============================================================================
# 1. PATHS AND EXPERIMENT SETTINGS
# ============================================================================

# Set these paths directly or supply the corresponding environment variables.
# Relative defaults are resolved from the working directory.
TRAIN_CSV = Path(os.environ.get(
    "OLCI_TRAIN_CSV",
    "data/01_TRAIN_6810_OLCI_21Features_Final.csv"
))

TEST_CSV = Path(os.environ.get(
    "OLCI_TEST_CSV",
    "data/02_TEST_1700_OLCI_21Features_Final.csv"
))

OUT = Path(os.environ.get(
    "OLCI_HYPERMOEVAE_V1_OUTPUT_DIR",
    "results/sentinel3/HyperMoEVAE_V1"
))

SEED = 42

TARGETS = ["Chla", "TSS", "aCDOM440"]

EXPERIMENTS = {
    "Individual_Chla": ["Chla"],
    "Individual_TSS": ["TSS"],
    "Individual_aCDOM440": ["aCDOM440"],
    "Joint_PartialLabels": TARGETS
}

EXPECTED_TRAIN = 6810
EXPECTED_TEST = 1700
N_BANDS = 9
N_FEATURES = 21

N_FOLDS = 5
N_EXPERTS = 4
TOP_K = 2

FINAL_HPO_TRIALS = 12
OUTER_HPO_TRIALS = 4
INNER_SPLITS = 2

HPO_MAX_EPOCHS = 90
HPO_PATIENCE = 15
MIN_EPOCHS = 10

MC_DRAWS = 31
PRED_BATCH = 512

RUN_5FOLD = True
RUN_LORO = True
RUN_INDEPENDENT = True
APPLY_OOF_INTERVAL_CALIBRATION = True

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.set_num_threads(
    min(6, max(1, (os.cpu_count() or 2) // 2))
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

VERSION = "OLCI_MoEVAE_V1_Nested_SingleModel_6810_21Features_v1"




def seed_everything(s):
    random.seed(int(s))
    np.random.seed(int(s))
    torch.manual_seed(int(s))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(s))


seed_everything(SEED)


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for part in iter(lambda: f.read(2**20), b""):
            h.update(part)
    return h.hexdigest()


# ============================================================================
# 2. LOAD DATA AND PERFORM QUALITY CHECKS
# ============================================================================

if not TRAIN_CSV.is_file() or not TEST_CSV.is_file():
    raise FileNotFoundError(
        "Check TRAIN_CSV and TEST_CSV paths."
    )

tr = pd.read_csv(
    TRAIN_CSV, low_memory=False
).reset_index(drop=True)

te = pd.read_csv(
    TEST_CSV, low_memory=False
).reset_index(drop=True)

if (len(tr), len(te)) != (EXPECTED_TRAIN, EXPECTED_TEST):
    raise ValueError(
        f"Unexpected rows: train={len(tr)}, test={len(te)}"
    )

RRS_FEATURES = [
    "OLCI_Rrs_412.500",
    "OLCI_Rrs_442.500",
    "OLCI_Rrs_490.000",
    "OLCI_Rrs_510.000",
    "OLCI_Rrs_560.000",
    "OLCI_Rrs_620.000",
    "OLCI_Rrs_665.000",
    "OLCI_Rrs_673.750",
    "OLCI_Rrs_681.250",
]

ENGINEERED_FEATURES = [
    "BR_560_665",
    "BR_490_560",
    "BR_443_490",
    "BR_620_560",
    "BR_412_443",
    "MBR_OC4",
    "LH_560",
    "LH_620",
    "LH_674",
    "CI",
    "NFHI_1",
    "NFHI_2",
]

FEATURES = RRS_FEATURES + ENGINEERED_FEATURES

if len(RRS_FEATURES) != N_BANDS or len(FEATURES) != N_FEATURES:
    raise ValueError("Expected nine raw OLCI bands and 12 indices.")

for name, df in [("train", tr), ("test", te)]:
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing features {missing}")
    if [c for c in df.columns if c in FEATURES] != FEATURES:
        raise ValueError(f"{name}: unexpected OLCI feature order.")


REQUIRED = [
    "ID", "Dataset_ID", "Site_name",
    "Latitude", "Longitude", "Region_ID"
] + TARGETS

for name, df in [("train", tr), ("test", te)]:

    miss = [c for c in REQUIRED if c not in df.columns]

    if miss:
        raise ValueError(f"Missing {name} columns: {miss}")

    if df.ID.isna().any() or df.ID.astype(str).duplicated().any():
        raise ValueError(
            f"Missing or repeated IDs inside {name}."
        )

    if df.Region_ID.isna().any():
        raise ValueError(f"Missing Region_ID in {name}.")

    for c in FEATURES + TARGETS + ["Latitude", "Longitude"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    if not np.isfinite(df[FEATURES].to_numpy(float)).all():
        raise ValueError(f"{name}: nonfinite OLCI predictors.")

    # Negative engineered line heights are valid; only raw Rrs must be nonnegative.
    rr = df[RRS_FEATURES].to_numpy(float)
    if np.any(rr < 0):
        raise ValueError(f"{name}: negative raw OLCI Rrs. QC upstream first.")

    if df.ID.astype(str).str.strip().eq("GID_7323").any():
        raise ValueError(f"{name}: GID_7323 is present in the revised dataset.")

    if np.any(np.ptp(rr, axis=1) < 1e-12):
        warnings.warn(
            f"{name}: flat Rrs spectra detected."
        )

if set(tr.ID.astype(str)) & set(te.ID.astype(str)):
    raise ValueError("Train/test IDs overlap.")

hash_tr = pd.util.hash_pandas_object(
    tr[RRS_FEATURES].round(12),
    index=False
).to_numpy()

hash_te = pd.util.hash_pandas_object(
    te[RRS_FEATURES].round(12),
    index=False
).to_numpy()

if np.intersect1d(hash_tr, hash_te).size:
    raise ValueError(
        "Identical spectra exist across train/test: "
        "stop to avoid leakage."
    )


def site_keyset(df):
    invalid = {
        "", "nan", "none", "na",
        "n/a", "unknown", "0"
    }
    keys = set()

    for a, b in zip(
        df.Dataset_ID.fillna("").astype(str)
        .str.strip().str.casefold(),
        df.Site_name.fillna("").astype(str)
        .str.strip().str.casefold()
    ):
        if a not in invalid and b not in invalid:
            keys.add((a, b))

    return keys


manifest = {
    "version": VERSION,
    "train_sha256": digest(TRAIN_CSV),
    "test_sha256": digest(TEST_CSV),
    "features": FEATURES,
    "input_preprocessing": "raw9_row_log_minmax_1_10_plus_indices12_fold_robust",
    "expected_train": EXPECTED_TRAIN,
    "expected_test": EXPECTED_TEST,
    "run_5fold": RUN_5FOLD,
    "run_loro": RUN_LORO,
    "run_independent": RUN_INDEPENDENT,
    "oof_interval_calibration": APPLY_OOF_INTERVAL_CALIBRATION,
    "seed": SEED,
    "experts": N_EXPERTS,
    "top_k": TOP_K,
    "final_trials": FINAL_HPO_TRIALS,
    "outer_trials": OUTER_HPO_TRIALS,
    "inner_splits": INNER_SPLITS,
    "max_epochs": HPO_MAX_EPOCHS,
    "mc_draws": MC_DRAWS
}

manifest_path = OUT / "QC" / "Run_Identity.json"

if manifest_path.exists():
    previous = json.loads(manifest_path.read_text())

    if previous != manifest:
        raise RuntimeError(
            "Output folder contains a different dataset/settings. "
            "Choose a new OUT folder."
        )

elif OUT.exists() and any(p.is_file() for p in OUT.rglob("*")):
    raise RuntimeError(
        "Existing files without a compatible run manifest. "
        "Back up the existing output directory or choose a fresh OUT."
    )

for sub in [
    "QC",
    "Hyperparameter_Search",
    "5Fold",
    "LORO",
    "Independent_Test",
    "Comparisons",
    "Figures",
    "Diagnostics"
]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)

manifest_path.write_text(
    json.dumps(manifest, indent=2), encoding="utf-8"
)


shared_sites = site_keyset(tr) & site_keyset(te)

pd.DataFrame(
    sorted(shared_sites),
    columns=["Dataset_ID", "Site_name"]
).to_csv(
    OUT / "QC" / "Shared_Sites_Train_Test.csv",
    index=False
)

if shared_sites:
    warnings.warn(
        f"Train/test share {len(shared_sites)} "
        "source/site names: holdout is NOT site-independent."
    )


def targets_and_mask(df):
    y = df[TARGETS].to_numpy(float)
    mask = np.isfinite(y) & (y > 0)

    for j, t in enumerate(TARGETS):
        if "Has_" + t in df.columns:

            flag = pd.to_numeric(
                df["Has_" + t],
                errors="coerce"
            ).fillna(0).to_numpy()

            bad = (flag == 1) & ~mask[:, j]

            if np.any(bad):
                raise ValueError(
                    f"{t}: {bad.sum()} invalid labels "
                    "flagged observed"
                )

            mask[:, j] &= (flag == 1)

    # Dummy value only for missing labels.
    # These observations are excluded by the target mask.
    y = np.where(mask, y, 1.0)

    return y.astype(np.float32), mask


Y_DEV, M_DEV = targets_and_mask(tr)
Y_TEST, M_TEST = targets_and_mask(te)


# Paper-inspired per-spectrum logarithmic normalization.
# Emphasizes spectral shape, with each Rrs spectrum mapped to [1, 10].
def transform_rrs(rrs):
    x = 10.0 * np.log(
        np.maximum(rrs.astype(np.float64), 0.0) + 1e-5
    )

    lo = x.min(axis=1, keepdims=True)
    hi = x.max(axis=1, keepdims=True)

    x = 1.0 + 9.0 * (x - lo) / np.maximum(hi - lo, 1e-8)

    return x.astype(np.float32)


# Keep untransformed feature arrays; each model fits its own index scaler.
X_DEV = tr[FEATURES].to_numpy(np.float64)
X_TEST = te[FEATURES].to_numpy(np.float64)


def transform_inputs(X, norm):
    """Apply original spectrum normalization to raw bands only,
    then apply the partition-fitted robust scaler to the 12 indices.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != N_FEATURES:
        raise ValueError(f"Expected {N_FEATURES} features in the original order.")
    if not np.isfinite(X).all() or np.any(X[:, :N_BANDS] < 0):
        raise ValueError("Invalid OLCI input values.")
    spectral = transform_rrs(X[:, :N_BANDS])
    indices = (
        X[:, N_BANDS:] - np.asarray(norm["index_center"])
    ) / np.asarray(norm["index_scale"])
    result = np.concatenate([spectral, indices], axis=1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite values after OLCI input preprocessing.")
    return result


# ============================================================================
# 3. BUILD SITE GROUPS TO PREVENT CROSS-VALIDATION LEAKAGE
# ============================================================================

def site_groups(df, spec_hashes):

    n = len(df)
    parent = list(range(n))
    first = {}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def merge(a, b):
        a, b = find(a), find(b)

        if a != b:
            parent[b] = a

    invalid = {
        "", "nan", "none", "na",
        "n/a", "unknown", "0"
    }

    for i in range(n):

        a = str(df.iloc[i]["Dataset_ID"]).strip().casefold()
        b = str(df.iloc[i]["Site_name"]).strip().casefold()

        keys = ["rrs:" + str(spec_hashes[i])]

        if a not in invalid and b not in invalid:
            keys.append("site:" + a + "|" + b)

        lat = df.iloc[i]["Latitude"]
        lon = df.iloc[i]["Longitude"]

        if (
            np.isfinite(lat)
            and np.isfinite(lon)
            and abs(lat) <= 90
            and abs(lon) <= 180
            and (lat != 0 or lon != 0)
        ):
            keys.append(f"coord:{lat:.4f}|{lon:.4f}")

        for key in keys:
            if key in first:
                merge(i, first[key])
            else:
                first[key] = i

    return np.array(
        [find(i) for i in range(n)],
        dtype=np.int64
    )


GROUPS = site_groups(tr, hash_tr)

REGIONS = sorted(
    tr.Region_ID.astype(str).unique().tolist()
)

if not set(te.Region_ID.astype(str)).issubset(REGIONS):
    raise ValueError(
        "Independent test contains a Region_ID "
        "absent from development data."
    )

if len(np.unique(GROUPS)) < N_FOLDS:
    raise ValueError(
        "Insufficient independent site groups."
    )

pd.DataFrame({
    "ID": tr.ID,
    "Region_ID": tr.Region_ID,
    "Site_Group": GROUPS
}).to_csv(
    OUT / "QC" / "Development_Site_Groups.csv",
    index=False
)


# ============================================================================
# 4. DATA AUDIT AND REPRODUCIBILITY
# ============================================================================

rows = []

for name, df, mask in [
    ("Development", tr, M_DEV),
    ("Independent", te, M_TEST)
]:
    for j, t in enumerate(TARGETS):

        rows.append({
            "Split": name,
            "Target": t,
            "Total": len(df),
            "Valid_Labels": int(mask[:, j].sum()),
            "Flat_Spectra": int(np.sum(
                np.ptp(
                    df[RRS_FEATURES].to_numpy(float),
                    axis=1
                ) < 1e-12
            )),
            "High_Rrs_Count": int(np.sum(
                df[RRS_FEATURES].max(axis=1) > 0.1
            ))
        })

pd.DataFrame(rows).to_csv(
    OUT / "QC" / "Dataset_Audit.csv",
    index=False
)



print(
    f"INPUT CHECK PASSED | device={DEVICE} | "
    f"train={len(tr)} | test={len(te)} | "
    f"bands={N_BANDS} | indices={len(ENGINEERED_FEATURES)} | "
    f"inputs={len(FEATURES)} | regions={REGIONS}"
)

print(pd.DataFrame(rows).to_string(index=False))


# ============================================================================
# 5. VARIATIONAL AUTOENCODER EXPERT
# ============================================================================

class VAEExpert(nn.Module):

    def __init__(self, d_in, d_out, width, latent, dropout):
        super().__init__()

        a = width
        b = max(32, width // 2)
        c = max(16, width // 4)

        self.encoder = nn.Sequential(
            nn.Linear(d_in, a),
            nn.LayerNorm(a),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),

            nn.Linear(a, b),
            nn.LeakyReLU(0.2),

            nn.Linear(b, c),
            nn.LeakyReLU(0.2)
        )

        self.mu = nn.Linear(c, latent)
        self.lv = nn.Linear(c, latent)

        self.decoder = nn.Sequential(
            nn.Linear(latent, c),
            nn.LeakyReLU(0.2),

            nn.Linear(c, b),
            nn.LeakyReLU(0.2),

            nn.Linear(b, a),
            nn.LeakyReLU(0.2),

            nn.Linear(a, d_out)
        )

    def forward(self, x, sample_latent):

        h = self.encoder(x)

        mu = self.mu(h)
        lv = self.lv(h).clamp(-12, 8)

        if sample_latent:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        else:
            z = mu

        prediction = self.decoder(z)

        kl = -0.5 * (
            1 + lv - mu.pow(2) - lv.exp()
        ).sum(dim=1)

        return prediction, kl


# ============================================================================
# 6. SPARSE MIXTURE-OF-EXPERTS VAE
# ============================================================================

class HyperMoEVAE(nn.Module):

    def __init__(self, d_in, d_out, hp):
        super().__init__()

        self.hp = dict(hp)

        self.experts = nn.ModuleList([
            VAEExpert(
                d_in,
                d_out,
                hp["width"],
                hp["latent"],
                hp["dropout"]
            )
            for _ in range(N_EXPERTS)
        ])

        self.gate = nn.Linear(d_in, N_EXPERTS)
        self.noise = nn.Linear(d_in, N_EXPERTS)

        nn.init.zeros_(self.noise.weight)
        nn.init.constant_(self.noise.bias, -3.0)

        nn.init.normal_(self.gate.weight, std=0.01)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x, sample_latent=None):

        if sample_latent is None:
            sample_latent = self.training

        logits = self.gate(x)

        if self.training:
            noise_sigma = (
                F.softplus(self.noise(x))
                * self.hp["gate_noise_scale"]
            )

            logits = (
                logits
                + torch.randn_like(logits) * noise_sigma
            )

        values, indices = torch.topk(
            logits,
            TOP_K,
            dim=1
        )

        gates = torch.zeros_like(logits).scatter(
            1,
            indices,
            F.softmax(values, dim=1)
        )

        predictions = []
        kl_values = []

        for expert in self.experts:

            pred, kl = expert(x, sample_latent)

            predictions.append(pred)
            kl_values.append(kl)

        predictions = torch.stack(
            predictions, dim=1
        )

        kl_values = torch.stack(
            kl_values, dim=1
        )

        output = (
            predictions * gates.unsqueeze(-1)
        ).sum(dim=1)

        weighted_kl = (
            (kl_values * gates).sum(dim=1).mean()
            / self.hp["latent"]
        )

        importance = gates.mean(dim=0)

        balance = N_EXPERTS * (
            (importance - 1 / N_EXPERTS) ** 2
        ).sum()

        return output, weighted_kl, balance, gates


# ============================================================================
# 7. MISSING-LABEL-AWARE LOSS AND TARGET PREPROCESSING
# ============================================================================

def masked_mae(pred, y, mask):

    valid = mask.to(dtype=pred.dtype)

    per_target = (
        ((pred - y).abs() * valid).sum(dim=0)
        / valid.sum(dim=0).clamp_min(1.0)
    )

    active = (
        valid.sum(dim=0) > 0
    ).to(pred.dtype)

    return (
        (per_target * active).sum()
        / active.sum().clamp_min(1.0)
    )


def get_norm(indices, selected):

    mu = []
    sd = []

    for t in selected:

        j = TARGETS.index(t)
        valid = M_DEV[indices, j]

        if valid.sum() < 40:
            raise ValueError(
                f"Fewer than 40 training labels for {t}."
            )

        log = np.log10(
            Y_DEV[indices, j][valid].astype(np.float64)
        )

        mu.append(float(log.mean()))
        sd.append(float(max(log.std(), 1e-5)))

    # Fit only on labeled rows of this model's training partition.
    selected_cols = [TARGETS.index(t) for t in selected]
    train_labeled = M_DEV[indices][:, selected_cols].any(axis=1)
    scaler = RobustScaler(quantile_range=(25, 75)).fit(
        X_DEV[indices][train_labeled, N_BANDS:]
    )

    return {
        "targets": list(selected),
        "log_mu": mu,
        "log_std": sd,
        "index_center": scaler.center_.tolist(),
        "index_scale": scaler.scale_.tolist(),
        "input_preprocessing": "raw9_row_log_minmax_1_10_plus_indices12_fold_robust"
    }


def dataset_tensors(X, Y, M, selected, norm):

    js = [TARGETS.index(t) for t in selected]

    mask = M[:, js]

    z = np.zeros(
        (len(X), len(js)),
        dtype=np.float32
    )

    for k, j in enumerate(js):

        z[mask[:, k], k] = (
            np.log10(Y[mask[:, k], j])
            - norm["log_mu"][k]
        ) / norm["log_std"][k]

    return (
        torch.from_numpy(transform_inputs(X, norm)),
        torch.from_numpy(z),
        torch.from_numpy(mask.copy())
    )


# ============================================================================
# 8. TRAIN ONE HYPER-MOE-VAE
# ============================================================================

def fit_one(
    train_idx,
    selected,
    hp,
    seed,
    *,
    val_idx=None,
    fixed_epochs=None
):

    seed_everything(seed)

    train_idx = np.asarray(
        train_idx,
        dtype=int
    )

    norm = get_norm(train_idx, selected)

    x, y, m = dataset_tensors(
        X_DEV[train_idx],
        Y_DEV[train_idx],
        M_DEV[train_idx],
        selected,
        norm
    )

    keep = m.any(dim=1)

    x = x[keep]
    y = y[keep]
    m = m[keep]

    loader = DataLoader(
        TensorDataset(x, y, m),
        batch_size=hp["batch_size"],
        shuffle=True,
        num_workers=0
    )

    model = HyperMoEVAE(
        len(FEATURES),
        len(selected),
        hp
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=hp["lr"],
        weight_decay=hp["weight_decay"]
    )

    if val_idx is not None:

        vx, vy, vm = dataset_tensors(
            X_DEV[val_idx],
            Y_DEV[val_idx],
            M_DEV[val_idx],
            selected,
            norm
        )

        keep = vm.any(dim=1)

        vx = vx[keep].to(DEVICE)
        vy = vy[keep].to(DEVICE)
        vm = vm[keep].to(DEVICE)

        if len(vx) < 10:
            raise ValueError(
                "Insufficient labeled validation observations."
            )

    epochs = int(
        fixed_epochs or HPO_MAX_EPOCHS
    )

    best = float("inf")
    best_epoch = 0
    best_state = None
    wait = 0

    for epoch in range(1, epochs + 1):

        model.train()

        for xb, yb, mb in loader:

            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            mb = mb.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            pred, kl, balance, _ = model(xb)

            loss = (
                masked_mae(pred, yb, mb)
                + hp["kl_weight"] * kl
                + hp["balance_weight"] * balance
            )

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Non-finite training loss"
                )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                5.0
            )

            optimizer.step()

        if val_idx is not None:

            model.eval()

            with torch.no_grad():

                parts = []
                counts = []

                for i in range(
                    0, len(vx), PRED_BATCH
                ):

                    yp, _, _, _ = model(
                        vx[i:i + PRED_BATCH],
                        sample_latent=False
                    )

                    mm = vm[i:i + PRED_BATCH]
                    yy = vy[i:i + PRED_BATCH]

                    parts.append(
                        float(
                            (
                                (yp - yy).abs() * mm
                            ).sum().item()
                        )
                    )

                    counts.append(
                        int(mm.sum().item())
                    )

                score = (
                    sum(parts)
                    / max(1, sum(counts))
                )

            if (
                np.isfinite(score)
                and score < best - 1e-4
            ):

                best = score
                best_epoch = epoch
                wait = 0

                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }

            else:
                wait += 1

            if (
                epoch >= MIN_EPOCHS
                and wait >= HPO_PATIENCE
            ):
                break

    if val_idx is not None:

        if best_state is None:
            raise RuntimeError(
                "No valid early-stop checkpoint"
            )

        model.load_state_dict(best_state)

        return (
            model,
            norm,
            float(best),
            int(best_epoch)
        )

    return model, norm, None, epochs


# ============================================================================
# 9. GROUPED INNER VALIDATION
# ============================================================================

def inner_splits(indices, seed):

    indices = np.asarray(
        indices,
        dtype=int
    )

    groups = GROUPS[indices]

    region = (
        tr.Region_ID.iloc[indices]
        .astype(str)
        .to_numpy()
    )

    cv = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=int(seed)
    )

    pairs = []

    for a, b in cv.split(
        np.zeros(len(indices)),
        region,
        groups
    ):

        if set(groups[a]) & set(groups[b]):
            raise RuntimeError(
                "Inner group leakage."
            )

        pairs.append(
            (indices[a], indices[b])
        )

        if len(pairs) == INNER_SPLITS:
            break

    return pairs


# ============================================================================
# 10. OPTUNA HYPERPARAMETER SEARCH SPACE
# ============================================================================

def suggest_hp(trial):

    return {
        "width": trial.suggest_categorical(
            "width", [96, 128, 192]
        ),

        "latent": trial.suggest_categorical(
            "latent", [8, 16, 32]
        ),

        "dropout": trial.suggest_categorical(
            "dropout", [0.0, 0.05, 0.10]
        ),

        "batch_size": trial.suggest_categorical(
            "batch_size", [128, 256]
        ),

        "lr": trial.suggest_float(
            "lr", 1e-4, 2e-3, log=True
        ),

        "weight_decay": trial.suggest_float(
            "weight_decay", 1e-7, 1e-3, log=True
        ),

        "kl_weight": trial.suggest_float(
            "kl_weight", 1e-5, 1e-2, log=True
        ),

        "balance_weight": trial.suggest_float(
            "balance_weight", 1e-3, 1e-1, log=True
        ),

        "gate_noise_scale": trial.suggest_categorical(
            "gate_noise_scale", [0.5, 1.0, 2.0]
        )
    }


def tune(indices, selected, folder, n_trials, seed):

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    pairs = inner_splits(indices, seed)

    storage = (
        "sqlite:///"
        + (folder / "optuna.sqlite3").as_posix()
    )

    study = optuna.create_study(
        study_name="HyperMoEVAE",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(
            seed=seed
        ),
        storage=storage,
        load_if_exists=True
    )

    def objective(trial):

        hp = suggest_hp(trial)

        scores = []
        epochs = []

        for f, (a, b) in enumerate(pairs):

            try:

                _, _, v, e = fit_one(
                    a,
                    selected,
                    hp,
                    seed + 1000 * trial.number + f * 31,
                    val_idx=b
                )

            except (
                ValueError,
                RuntimeError,
                FloatingPointError
            ) as ex:

                trial.set_user_attr(
                    "error",
                    repr(ex)[:300]
                )

                return float("inf")

            scores.append(v)
            epochs.append(e)

        chosen_epochs = int(
            np.clip(
                round(np.median(epochs)),
                MIN_EPOCHS,
                HPO_MAX_EPOCHS
            )
        )

        trial.set_user_attr(
            "best_epochs",
            chosen_epochs
        )

        return float(np.mean(scores))

    completed = sum(
        t.state == optuna.trial.TrialState.COMPLETE
        for t in study.trials
    )

    if completed < n_trials:

        study.optimize(
            objective,
            n_trials=n_trials - completed,
            gc_after_trial=True,
            show_progress_bar=False
        )

    successes = [
        t for t in study.trials
        if (
            t.state == optuna.trial.TrialState.COMPLETE
            and t.value is not None
            and np.isfinite(t.value)
        )
    ]

    if not successes:
        raise RuntimeError(
            f"No successful Optuna trial in {folder}."
        )

    best = min(
        successes,
        key=lambda t: t.value
    )

    summary = {
        "best_hyperparameters": best.params,
        "selected_epochs": best.user_attrs["best_epochs"],
        "best_inner_validation_MAE_standardized_log": float(
            best.value
        ),
        "successful_trials": len(successes),
        "requested_trials": n_trials
    }

    (
        folder / "Best_Hyperparameters.json"
    ).write_text(
        json.dumps(summary, indent=2)
    )

    pd.DataFrame([
        {
            "Trial": t.number,
            "Validation_Score": t.value,
            "Epochs": t.user_attrs.get("best_epochs"),
            **t.params
        }
        for t in successes
    ]).to_csv(
        folder / "All_Trials.csv",
        index=False
    )

    return (
        best.params,
        int(best.user_attrs["best_epochs"])
    )


# ============================================================================
# 11. STOCHASTIC PREDICTION FROM ONE HYPER-MOE-VAE
# ============================================================================

@torch.no_grad()
def predict_one(model, norm, X, selected, seed):

    model.eval()
    seed_everything(seed)

    result = {
        t: {
            "P05": [],
            "P50": [],
            "P95": [],
            "Log10_P50": [],
            "LatentSD_log10": []
        }
        for t in selected
    }

    mus = np.array(norm["log_mu"])
    sds = np.array(norm["log_std"])

    for start in range(
        0, len(X), PRED_BATCH
    ):

        xb = torch.from_numpy(
            transform_inputs(X[start:start + PRED_BATCH], norm)
        ).to(DEVICE)

        draws = []

        for _ in range(MC_DRAWS):

            pred, _, _, _ = model(
                xb,
                sample_latent=True
            )

            draws.append(
                pred.cpu().numpy()
            )

        draws = np.stack(
            draws,
            axis=0
        ).astype(np.float64)

        logdraws = (
            draws * sds[None, None, :]
            + mus[None, None, :]
        )

        raw = np.power(
            10.0,
            np.clip(logdraws, -12, 12)
        )

        for j, t in enumerate(selected):

            result[t]["P05"].extend(
                np.quantile(
                    raw[:, :, j], 0.05, axis=0
                ).tolist()
            )

            result[t]["P50"].extend(
                np.quantile(
                    raw[:, :, j], 0.50, axis=0
                ).tolist()
            )

            result[t]["P95"].extend(
                np.quantile(
                    raw[:, :, j], 0.95, axis=0
                ).tolist()
            )

            result[t]["Log10_P50"].extend(
                np.quantile(
                    logdraws[:, :, j], 0.50, axis=0
                ).tolist()
            )

            result[t]["LatentSD_log10"].extend(
                np.std(
                    logdraws[:, :, j], axis=0
                ).tolist()
            )

    return {
        t: {
            k: np.asarray(v)
            for k, v in obj.items()
        }
        for t, obj in result.items()
    }


# ============================================================================
# 12. OBSERVATION-LEVEL PREDICTION TABLE
# ============================================================================

def prediction_frame(df, indices, selected, preds):

    indices = np.asarray(
        indices,
        dtype=int
    )

    cols = [
        c for c in [
            "ID", "Dataset_ID", "Site_name",
            "Latitude", "Longitude",
            "Region_ID", "Region_Name"
        ]
        if c in df
    ]

    out = (
        df.iloc[indices][cols]
        .reset_index(drop=True)
        .copy()
    )

    out.insert(
        0,
        "Source_Row_Index",
        indices
    )

    for t in selected:

        j = TARGETS.index(t)

        if df is tr:
            truth = Y_DEV[indices, j]
            good = M_DEV[indices, j]
        else:
            truth = Y_TEST[indices, j]
            good = M_TEST[indices, j]

        out[t + "_Observed"] = np.where(
            good,
            truth,
            np.nan
        )

        for k, v in preds[t].items():
            out[t + "_" + k] = v

    return out


# ============================================================================
# 13. CALIBRATE FINAL HOLDOUT INTERVALS USING OOF RESIDUALS
# ============================================================================

def conformal_oof_calibration(cv_frames):

    qs = {}

    for name, df in cv_frames.items():

        qs[name] = {}

        for t in EXPERIMENTS[name]:

            obs = df[
                t + "_Observed"
            ].to_numpy(float)

            low = df[
                t + "_P05"
            ].to_numpy(float)

            up = df[
                t + "_P95"
            ].to_numpy(float)

            ok = (
                np.isfinite(obs)
                & (obs > 0)
                & np.isfinite(low)
                & (low > 0)
                & np.isfinite(up)
                & (up > 0)
            )

            if ok.sum() < 30:
                raise ValueError(
                    "Too few labeled OOF residuals for calibration"
                )

            score = np.maximum.reduce([
                np.log10(low[ok]) - np.log10(obs[ok]),
                np.log10(obs[ok]) - np.log10(up[ok]),
                np.zeros(ok.sum())
            ])

            n = len(score)

            qlevel = min(
                1.0,
                np.ceil((n + 1) * 0.90) / n
            )

            q = float(
                np.quantile(
                    score,
                    qlevel,
                    method="higher"
                )
            )

            qs[name][t] = {
                "q_log10": q,
                "N": n
            }

    (
        OUT / "QC" / "OOF_Interval_Calibration.json"
    ).write_text(
        json.dumps(qs, indent=2)
    )

    return qs


def extend_intervals(preds, selected, model_name, cal):

    if cal is None:
        return preds

    for t in selected:

        q = cal[model_name][t]["q_log10"]

        preds[t]["P05"] = 10.0 ** np.clip(
            np.log10(preds[t]["P05"]) - q,
            -12,
            12
        )

        preds[t]["P95"] = 10.0 ** np.clip(
            np.log10(preds[t]["P95"]) + q,
            -12,
            12
        )

    return preds


# ============================================================================
# 14. ALL MODEL EVALUATION METRICS
# ============================================================================

def metrics(df, t, model, stage, subset):

    obs = df[
        t + "_Observed"
    ].to_numpy(float)

    pred = df[
        t + "_P50"
    ].to_numpy(float)

    lo = df[
        t + "_P05"
    ].to_numpy(float)

    hi = df[
        t + "_P95"
    ].to_numpy(float)

    valid = (
        np.isfinite(obs)
        & (obs > 0)
        & np.isfinite(pred)
        & (pred > 0)
        & np.isfinite(lo)
        & np.isfinite(hi)
        & (lo > 0)
        & (hi > 0)
    )

    out = {
        "Stage": stage,
        "Model": model,
        "Target": t,
        "Subset": str(subset),
        "N": int(valid.sum()),
        "Invalid_Predictions": int(
            np.sum(
                np.isfinite(obs)
                & (obs > 0)
                & ~valid
            )
        )
    }

    keys = [
        "R2", "RMSE", "MAE",
        "R2_log10", "RMSE_log10",
        "MdSA_pct", "MdSR_pct",
        "SSPB_pct",
        "RMSLD", "RMSLE_ln", "RMSLE_log10",
        "Slope_raw", "Slope_log10",
        "Bias_raw", "Bias_log10",
        "PI90_Coverage_pct", "PI90_MeanWidth",
        "Mean_RawNLL"
    ]

    if valid.sum() == 0:
        return {
            **out,
            **{k: np.nan for k in keys}
        }

    y = obs[valid]
    p = pred[valid]
    lower = lo[valid]
    upper = hi[valid]

    a = np.log10(y)
    b = np.log10(p)

    ratio = np.log(p / y)

    med = float(np.median(ratio))

    mdsa = 100 * np.expm1(
        np.median(np.abs(ratio))
    )

    def slope(x, z):
        if len(x) > 2 and np.std(x) > 0:
            return float(
                linregress(x, z).slope
            )
        return np.nan

    out.update({

        "R2": (
            float(r2_score(y, p))
            if len(y) > 1 else np.nan
        ),

        "RMSE": float(
            np.sqrt(mean_squared_error(y, p))
        ),

        "MAE": float(
            mean_absolute_error(y, p)
        ),

        "R2_log10": (
            float(r2_score(a, b))
            if len(y) > 1 else np.nan
        ),

        "RMSE_log10": float(
            np.sqrt(np.mean((a - b) ** 2))
        ),

        "MdSA_pct": float(mdsa),
        "MdSR_pct": float(mdsa),

        "SSPB_pct": float(
            100 * np.sign(med) * np.expm1(abs(med))
        ),

        "RMSLD": float(
            np.sqrt(
                np.mean(
                    (np.log1p(p) - np.log1p(y)) ** 2
                )
            )
        ),

        "RMSLE_ln": float(
            np.sqrt(
                np.mean(
                    (np.log(p) - np.log(y)) ** 2
                )
            )
        ),

        "RMSLE_log10": float(
            np.sqrt(np.mean((a - b) ** 2))
        ),

        "Slope_raw": slope(y, p),
        "Slope_log10": slope(a, b),

        "Bias_raw": float(np.mean(p - y)),
        "Bias_log10": float(np.mean(b - a)),

        "PI90_Coverage_pct": float(
            100 * np.mean(
                (y >= lower) & (y <= upper)
            )
        ),

        "PI90_MeanWidth": float(
            np.mean(upper - lower)
        ),

        # No normalized output probability density is fitted.
        "Mean_RawNLL": np.nan
    })

    return out


# ============================================================================
# 15. POOLED, REGIONAL AND FOLD-LEVEL METRICS
# ============================================================================

def summarize(frames, stage, folder, has_folds=False):

    pooled = []
    regional = []
    folds = []

    for name, df in frames.items():

        for t in EXPERIMENTS[name]:

            pooled.append(
                metrics(df, t, name, stage, "ALL")
            )

            for r, part in df.groupby("Region_ID"):
                regional.append(
                    metrics(
                        part, t, name, stage, str(r)
                    )
                )

            if has_folds:

                for r, part in df.groupby("Fold"):
                    folds.append(
                        metrics(
                            part,
                            t,
                            name,
                            stage,
                            f"Fold_{r}"
                        )
                    )

    pd.DataFrame(pooled).to_csv(
        folder / "Main_Pooled_Metrics.csv",
        index=False
    )

    pd.DataFrame(regional).to_csv(
        folder / "Regional_Metrics.csv",
        index=False
    )

    if has_folds:

        fold_df = pd.DataFrame(folds)

        fold_df.to_csv(
            folder / "Fold_Metrics.csv",
            index=False
        )

        nums = (
            fold_df
            .select_dtypes(include=np.number)
            .columns
            .difference(["N", "Invalid_Predictions"])
        )

        (
            fold_df.groupby(["Model", "Target"])[list(nums)]
            .agg(["mean", "std"])
            .to_csv(folder / "Fold_Mean_SD.csv")
        )

    return pd.DataFrame(pooled)


# ============================================================================
# 16. INDIVIDUAL VERSUS JOINT RETRIEVAL
# ============================================================================

def compare_individual_joint(frames, stage):

    joint = frames["Joint_PartialLabels"]

    complete = set(
        joint.loc[
            joint[
                [t + "_Observed" for t in TARGETS]
            ].notna().all(axis=1),
            "Source_Row_Index"
        ]
    )

    rows = []

    for t in TARGETS:

        individual = frames["Individual_" + t]

        keys = [
            "Source_Row_Index",
            t + "_Observed",
            t + "_P05",
            t + "_P50",
            t + "_P95"
        ]

        merged = individual[keys].merge(
            joint[keys],
            on="Source_Row_Index",
            suffixes=("_i", "_j"),
            validate="one_to_one"
        )

        for condition in [
            "TargetAvailable",
            "ThreeTargetsObserved"
        ]:

            if condition == "TargetAvailable":
                sub = merged
            else:
                sub = merged[
                    merged.Source_Row_Index.isin(complete)
                ]

            for model, suffix in [
                ("Individual_" + t, "i"),
                ("Joint_PartialLabels", "j")
            ]:

                x = pd.DataFrame({
                    t + "_" + k:
                    sub[
                        t + "_" + k + "_" + suffix
                    ].to_numpy()

                    for k in [
                        "Observed", "P05",
                        "P50", "P95"
                    ]
                })

                rows.append(
                    metrics(
                        x, t, model, stage, condition
                    )
                )

    pd.DataFrame(rows).to_csv(
        OUT / "Comparisons"
        / f"{stage}_Joint_vs_Individual_SameObservations.csv",
        index=False
    )


# ============================================================================
# 17. EXTREME PREDICTION ERROR DIAGNOSTICS
# ============================================================================

def diagnostics(frames, stage):

    rows = []

    for name, df in frames.items():

        for t in EXPERIMENTS[name]:

            y = df[
                t + "_Observed"
            ].to_numpy(float)

            p = df[
                t + "_P50"
            ].to_numpy(float)

            ok = (
                np.isfinite(y)
                & (y > 0)
                & np.isfinite(p)
                & (p > 0)
            )

            if not ok.any():
                continue

            columns = [
                c for c in [
                    "ID", "Region_ID", "Site_name",
                    "Source_Row_Index",
                    "Fold", "Held_Out_Region"
                ]
                if c in df
            ]

            x = df.loc[ok, columns].copy()

            x["Model"] = name
            x["Target"] = t
            x["Observed"] = y[ok]
            x["Predicted"] = p[ok]

            x["Abs_Error"] = np.abs(
                p[ok] - y[ok]
            )

            x["Squared_Error"] = (
                p[ok] - y[ok]
            ) ** 2

            x["Abs_Log10_Error"] = np.abs(
                np.log10(p[ok]) - np.log10(y[ok])
            )

            rows.append(
                x.nlargest(50, "Squared_Error")
            )

    if rows:

        pd.concat(
            rows,
            ignore_index=True
        ).to_csv(
            OUT / "Diagnostics"
            / f"{stage}_Top50_Squared_Errors.csv",
            index=False
        )


# ============================================================================
# 18. OBSERVED VERSUS PREDICTED SCATTER PLOTS
# ============================================================================

def draw_scatter(frames, stage):

    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 9),
        constrained_layout=True
    )

    for col, t in enumerate(TARGETS):

        for row, name in enumerate([
            "Individual_" + t,
            "Joint_PartialLabels"
        ]):

            df = frames[name]

            y = df[
                t + "_Observed"
            ].to_numpy(float)

            p = df[
                t + "_P50"
            ].to_numpy(float)

            ok = (
                np.isfinite(y)
                & (y > 0)
                & np.isfinite(p)
                & (p > 0)
            )

            ax = axes[row, col]

            ax.scatter(
                y[ok],
                p[ok],
                s=11,
                alpha=0.4,
                rasterized=True
            )

            if ok.sum():

                v = np.r_[y[ok], p[ok]]

                minimum = max(np.min(v), 1e-8)
                maximum = np.max(v)

                if maximum > minimum:
                    ax.plot(
                        [minimum, maximum],
                        [minimum, maximum],
                        "k--",
                        lw=1
                    )

            ax.set_xscale("log")
            ax.set_yscale("log")

            label = (
                "Individual"
                if row == 0 else "Joint"
            )

            ax.set_title(
                f"{stage} | {t} | {label} | N={ok.sum()}"
            )

            ax.set_xlabel("Observed")
            ax.set_ylabel("Predicted P50")

    fig.savefig(
        OUT / "Figures"
        / f"{stage}_Observed_vs_Predicted.png",
        dpi=220
    )

    plt.close(fig)


# ============================================================================
# 19. TRAIN AND EVALUATE ONE PARTITION
# ============================================================================

def run_partition(
    stage,
    name,
    selected,
    train_idx,
    eval_idx,
    folder,
    seed,
    source="Development",
    final_hp=None,
    final_epochs=None,
    cal=None
):

    folder = Path(folder)

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    predfile = folder / "Predictions.csv"

    if predfile.is_file():
        return pd.read_csv(
            predfile,
            low_memory=False
        )

    if final_hp is None:

        hp, epochs = tune(
            train_idx,
            selected,
            folder / "Inner_Tuning",
            OUTER_HPO_TRIALS,
            seed
        )

    else:
        hp = final_hp
        epochs = final_epochs

    model, norm, _, _ = fit_one(
        train_idx,
        selected,
        hp,
        seed + 800000,
        fixed_epochs=epochs
    )

    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "hyperparameters": hp,
            "epochs": epochs,
            "preprocessing": norm,
            "features": FEATURES,
            "targets": selected,
            "seed": seed + 800000
        },
        folder / "Model.pt"
    )

    model.to(DEVICE)

    if source == "Development":

        predictions = predict_one(
            model,
            norm,
            X_DEV[eval_idx],
            selected,
            seed + 900000
        )

        output = prediction_frame(
            tr,
            eval_idx,
            selected,
            predictions
        )

    else:

        predictions = predict_one(
            model,
            norm,
            X_TEST[eval_idx],
            selected,
            seed + 900000
        )

        predictions = extend_intervals(
            predictions,
            selected,
            name,
            cal
        )

        output = prediction_frame(
            te,
            eval_idx,
            selected,
            predictions
        )

    if stage == "5Fold":
        output["Fold"] = int(
            folder.name.replace("Fold_", "")
        )

    if stage == "LORO":
        output["Held_Out_Region"] = str(
            folder.name
        )

    output.to_csv(
        predfile,
        index=False,
        float_format="%.12g"
    )

    return output

# ============================================================================
# 20. STAGE 1: FINAL HYPERPARAMETER OPTIMIZATION
# ============================================================================

BEST = {}

for n, (name, selected) in enumerate(
    EXPERIMENTS.items()
):

    print(
        f"\n[HPO] {name}: "
        f"{FINAL_HPO_TRIALS} trials"
    )

    hp, epochs = tune(
        np.arange(len(tr)),
        selected,
        OUT / "Hyperparameter_Search" / name,
        FINAL_HPO_TRIALS,
        SEED + n * 1000
    )

    BEST[name] = {
        "hyperparameters": hp,
        "epochs": epochs
    }

(
    OUT / "Hyperparameter_Search"
    / "Final_Model_Configurations.json"
).write_text(
    json.dumps(BEST, indent=2)
)


# ============================================================================
# 21. STAGE 2: NESTED SITE-GROUPED 5-FOLD CROSS-VALIDATION
# ============================================================================

cv_frames = {}

if RUN_5FOLD:

    cv = StratifiedGroupKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    pairs = []

    assignment = np.full(
        len(tr), -1
    )

    for fold, (a, b) in enumerate(
        cv.split(
            X_DEV,
            tr.Region_ID.astype(str),
            GROUPS
        ),
        start=1
    ):

        if set(GROUPS[a]) & set(GROUPS[b]):
            raise RuntimeError(
                "Outer fold site leakage"
            )

        pairs.append((fold, a, b))
        assignment[b] = fold

    if (assignment < 0).any():
        raise RuntimeError(
            "Missing CV assignments"
        )

    pd.DataFrame({
        "ID": tr.ID,
        "Region_ID": tr.Region_ID,
        "Site_Group": GROUPS,
        "Fold": assignment
    }).to_csv(
        OUT / "5Fold"
        / "SiteGrouped_Fold_Assignments.csv",
        index=False
    )

    for n, (name, selected) in enumerate(
        EXPERIMENTS.items()
    ):

        pieces = []

        for fold, a, b in pairs:

            print(
                f"[5FOLD] {name} "
                f"{fold}/{N_FOLDS} | "
                f"train={len(a)} val={len(b)}"
            )

            result = run_partition(
                "5Fold",
                name,
                selected,
                a,
                b,
                OUT / "5Fold" / name / f"Fold_{fold}",
                SEED + n * 10000 + fold * 100
            )

            pieces.append(result)

        frame = (
            pd.concat(
                pieces,
                ignore_index=True
            )
            .sort_values("Source_Row_Index")
        )

        if (
            len(frame) != len(tr)
            or frame.Source_Row_Index.duplicated().any()
        ):
            raise RuntimeError(
                "Incorrect OOF sample coverage"
            )

        frame.to_csv(
            OUT / "5Fold" / name
            / "pooled_OOF_predictions.csv",
            index=False
        )

        cv_frames[name] = frame

    summarize(
        cv_frames,
        "5Fold",
        OUT / "5Fold",
        has_folds=True
    )

    compare_individual_joint(
        cv_frames,
        "5Fold"
    )

    diagnostics(
        cv_frames,
        "5Fold"
    )

    draw_scatter(
        cv_frames,
        "5Fold"
    )


# ============================================================================
# 22. STAGE 3: NESTED GEOGRAPHIC LEAVE-ONE-REGION-OUT
# ============================================================================

loro_frames = {}

if RUN_LORO:

    region_array = (
        tr.Region_ID
        .astype(str)
        .to_numpy()
    )

    for n, (name, selected) in enumerate(
        EXPERIMENTS.items()
    ):

        pieces = []

        for k, region in enumerate(
            REGIONS,
            start=1
        ):

            a = np.where(
                region_array != region
            )[0]

            b = np.where(
                region_array == region
            )[0]

            if set(GROUPS[a]) & set(GROUPS[b]):
                raise RuntimeError(
                    f"Site-group crosses LORO region {region}: "
                    "revise region/group audit"
                )

            print(
                f"[LORO] {name} "
                f"held-out={region} N={len(b)}"
            )

            result = run_partition(
                "LORO",
                name,
                selected,
                a,
                b,
                OUT / "LORO" / name / str(region),
                SEED + n * 10000 + k * 100
            )

            pieces.append(result)

        frame = (
            pd.concat(
                pieces,
                ignore_index=True
            )
            .sort_values("Source_Row_Index")
        )

        if (
            len(frame) != len(tr)
            or frame.Source_Row_Index.duplicated().any()
        ):
            raise RuntimeError(
                "Incorrect LORO coverage"
            )

        frame.to_csv(
            OUT / "LORO" / name
            / "pooled_LORO_predictions.csv",
            index=False
        )

        loro_frames[name] = frame

    summarize(
        loro_frames,
        "LORO",
        OUT / "LORO"
    )

    compare_individual_joint(
        loro_frames,
        "LORO"
    )

    diagnostics(
        loro_frames,
        "LORO"
    )

    draw_scatter(
        loro_frames,
        "LORO"
    )


# ============================================================================
# 23. STAGE 4: FINAL INDEPENDENT 20% TEST
# ============================================================================

ind_frames = {}

if RUN_INDEPENDENT:

    if (
        APPLY_OOF_INTERVAL_CALIBRATION
        and not cv_frames
    ):
        raise RuntimeError(
            "RUN_5FOLD=True is required "
            "for independent interval calibration"
        )

    calibration = (
        conformal_oof_calibration(cv_frames)
        if APPLY_OOF_INTERVAL_CALIBRATION
        else None
    )

    for n, (name, selected) in enumerate(
        EXPERIMENTS.items()
    ):

        print(
            f"[INDEPENDENT] {name} | "
            "full-development training, 1 model"
        )

        ind_frames[name] = run_partition(
            "Independent_Test",
            name,
            selected,
            np.arange(len(tr)),
            np.arange(len(te)),
            OUT / "Independent_Test" / name,
            SEED + n * 10000 + 987,
            source="Independent",
            final_hp=BEST[name]["hyperparameters"],
            final_epochs=BEST[name]["epochs"],
            cal=calibration
        )

        ind_frames[name].to_csv(
            OUT / "Independent_Test" / name
            / "independent_predictions.csv",
            index=False
        )

    summarize(
        ind_frames,
        "Independent_Test",
        OUT / "Independent_Test"
    )

    compare_individual_joint(
        ind_frames,
        "Independent_Test"
    )

    diagnostics(
        ind_frames,
        "Independent_Test"
    )

    draw_scatter(
        ind_frames,
        "Independent_Test"
    )


# ============================================================================
# 24. CONSOLIDATE ALL MODEL METRICS AND PLOTTING DATA
# ============================================================================

all_tables = []
plot_rows = []

stages = [
    ("5Fold", cv_frames),
    ("LORO", loro_frames),
    ("Independent_Test", ind_frames)
]

for stage, frames in stages:

    if not frames:
        continue

    all_tables.append(
        pd.read_csv(
            OUT / stage / "Main_Pooled_Metrics.csv"
        )
    )

    for name, df in frames.items():

        for t in EXPERIMENTS[name]:

            columns = [
                c for c in [
                    "ID", "Dataset_ID", "Site_name",
                    "Latitude", "Longitude",
                    "Region_ID", "Region_Name",
                    "Source_Row_Index",
                    "Fold", "Held_Out_Region"
                ]
                if c in df
            ]

            x = df[columns].copy()

            x.insert(0, "Stage", stage)
            x.insert(1, "Model", name)
            x.insert(2, "Target", t)

            mapping = [
                ("Observed", "Observed"),
                ("P05", "Predicted_P05"),
                ("P50", "Predicted_P50"),
                ("P95", "Predicted_P95"),
                ("Log10_P50", "Predicted_Log10_P50"),
                ("LatentSD_log10", "LatentSD_log10")
            ]

            for src, dst in mapping:
                x[dst] = df[
                    t + "_" + src
                ].to_numpy()

            x["Residual_PredMinusObserved"] = (
                x.Predicted_P50 - x.Observed
            )

            x["Absolute_Error"] = (
                x.Residual_PredMinusObserved.abs()
            )

            x["Squared_Error"] = (
                x.Residual_PredMinusObserved ** 2
            )

            x["PI90_Width"] = (
                x.Predicted_P95
                - x.Predicted_P05
            )

            x["PI90_Contains_Observed"] = np.where(
                x.Observed.notna(),
                (
                    (x.Observed >= x.Predicted_P05)
                    & (x.Observed <= x.Predicted_P95)
                ).astype(float),
                np.nan
            )

            plot_rows.append(x)

if all_tables:

    m = pd.concat(
        all_tables,
        ignore_index=True
    )

    m.to_csv(
        OUT / "All_Stages_All_Metrics.csv",
        index=False
    )

    main_columns = [
        "Stage", "Model", "Target", "N",
        "R2", "RMSE", "MAE",
        "R2_log10", "RMSE_log10",
        "MdSA_pct", "SSPB_pct",
        "Bias_raw", "Bias_log10",
        "PI90_Coverage_pct",
        "PI90_MeanWidth"
    ]

    m[main_columns].to_csv(
        OUT / "Main_Paper_Three_Stage_Metrics.csv",
        index=False
    )

    display_columns = [
        "Stage", "Model", "Target", "N",
        "R2", "R2_log10",
        "RMSE", "MAE",
        "MdSA_pct", "SSPB_pct",
        "PI90_Coverage_pct"
    ]

    print("\nFINAL METRICS")

    print(
        m[display_columns].to_string(index=False)
    )

if plot_rows:

    pd.concat(
        plot_rows,
        ignore_index=True
    ).to_csv(
        OUT / "Plotting_Data_All_Stages.csv",
        index=False
    )

print("\nDONE. Outputs:", OUT)

print(
    "NOTE: One Hyper-MoE-VAE per final/outer partition; "
    "NO deep ensemble."
)

print(
    "NOTE: Independent PI90 intervals expanded using OOF residuals; "
    "not guaranteed under geographic shift."
)

print(
    "NOTE: Mean_RawNLL is NaN because this scalar model "
    "is not a likelihood density estimator."
)