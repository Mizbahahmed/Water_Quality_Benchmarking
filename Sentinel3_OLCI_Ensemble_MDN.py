
# ================================================================
# MDN V6 — SENTINEL-3 OLCI GLOBAL WATER QUALITY RETRIEVAL
# ================================================================
#
# Targets: Chla, TSS, aCDOM440
# Inputs: 9 OLCI Rrs bands + 12 engineered features (21 total)
#
# Models:
#   Individual_Chla
#   Individual_TSS
#   Individual_aCDOM440
#   Joint_PartialLabels
#
# Stage 1: Development-only Optuna tuning
# Stage 2: Nested site-grouped five-fold CV
# Stage 3: Nested geographic LORO
# Stage 4: Post-selected 20% holdout evaluation (not untouched)
#
# Files are read-only. Original CSV files are never modified.
# ================================================================

import os
import json
import random
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna
import torch

from scipy.special import logsumexp, ndtr
from scipy.stats import norm
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)
from torch import nn
from torch.nn import functional as F


# ================================================================
# 1. USER INPUT AND OUTPUT PATHS
# ================================================================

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
    "OLCI_MDN_OUTPUT_DIR",
    "results/sentinel3/MDN"
))

# Preserve any previous incompatible run in a sibling folder.
# Set False to stop instead of automatically archiving it.
ARCHIVE_PREVIOUS_RESULTS = True


# ================================================================
# 2. EXPERIMENT CONFIGURATION
# ================================================================

SEED = 42

TARGETS = ["Chla", "TSS", "aCDOM440"]

EXPERIMENTS = {
    "Individual_Chla": ["Chla"],
    "Individual_TSS": ["TSS"],
    "Individual_aCDOM440": ["aCDOM440"],
    "Joint_PartialLabels": TARGETS
}

N_FOLDS = 5

# Ten independent MDNs, consistent across experiments.
ENSEMBLE_SIZE = 10

# Hyperparameter tuning
FINAL_TUNING_TRIALS = 16
OUTER_TUNING_TRIALS = 6

FINAL_INNER_SPLITS = 2
OUTER_INNER_SPLITS = 1

MAX_EPOCHS = 180
EARLY_STOP_PATIENCE = 22
MIN_EPOCHS = 12

PRED_BATCH_SIZE = 512
MIN_LABELLED_TRAIN = 40

RUN_5FOLD = True
RUN_LORO = True
RUN_INDEPENDENT = True

N_THREADS = min(
    6,
    max(1, (os.cpu_count() or 2) // 2)
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CODE_VERSION = (
    "MDN_V6_nested_masked_covariance_10member_1.0_OLCI21_6810"
)

FOLDERS = [
    "QC",
    "Hyperparameter_Search",
    "5Fold",
    "LORO",
    "Independent_Test",
    "Comparisons",
    "Figures",
    "Diagnostics"
]

optuna.logging.set_verbosity(
    optuna.logging.WARNING
)

torch.set_num_threads(N_THREADS)


def seed_all(seed):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


seed_all(SEED)

print("=" * 80)
print("MDN V6 — SENTINEL-3 OLCI")
print("=" * 80)
print("Device:", DEVICE)
print("Training:", TRAIN_CSV)
print("Testing :", TEST_CSV)
print("Output  :", OUT)


# ================================================================
# 3. INPUT DATA VERIFICATION
# ================================================================

def file_digest(path):
    h = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(
            lambda: file.read(2 ** 20),
            b""
        ):
            h.update(block)

    return h.hexdigest()


if not TRAIN_CSV.is_file():
    raise FileNotFoundError(
        f"Training file missing: {TRAIN_CSV}"
    )

if not TEST_CSV.is_file():
    raise FileNotFoundError(
        f"Independent file missing: {TEST_CSV}"
    )

tr = pd.read_csv(
    TRAIN_CSV,
    low_memory=False
).reset_index(drop=True)

te = pd.read_csv(
    TEST_CSV,
    low_memory=False
).reset_index(drop=True)

# Verify the revised development CSV and the 1700-row holdout.
if len(tr) != 6810 or len(te) != 1700:
    raise ValueError(
        f"Unexpected V6 row counts: training={len(tr)}, test={len(te)}. "
        "Expected 6810 training and 1700 test rows."
    )

# The input CSV is already revised. This is a check, not a row filter.
for name, df in [("train", tr), ("test", te)]:
    if "ID" not in df.columns:
        raise ValueError(f"{name}: missing ID column.")
    if df["ID"].astype(str).str.strip().eq("GID_7323").any():
        raise ValueError(f"{name}: GID_7323 is still present in the input CSV.")
print("Input audit: GID_7323 is absent; no observations removed by code.")

# Keep the exact feature order from the harmonized OLCI CSV.
RRS_FEATURES = [
    "OLCI_Rrs_412.500",
    "OLCI_Rrs_442.500",
    "OLCI_Rrs_490.000",
    "OLCI_Rrs_510.000",
    "OLCI_Rrs_560.000",
    "OLCI_Rrs_620.000",
    "OLCI_Rrs_665.000",
    "OLCI_Rrs_673.750",
    "OLCI_Rrs_681.250"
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
    "NFHI_2"
]

FEATURES = RRS_FEATURES + ENGINEERED_FEATURES

if len(FEATURES) != 21:
    raise ValueError("Expected 21 OLCI input features.")

for name, df in [("train", tr), ("test", te)]:
    missing_features = [c for c in FEATURES if c not in df.columns]
    if missing_features:
        raise ValueError(f"{name}: missing OLCI features {missing_features}")
    if list(c for c in df.columns if c in FEATURES) != FEATURES:
        raise ValueError(f"{name}: OLCI feature column order differs.")

# Only raw reflectance bands have physical wavelengths.
WAVES = np.array([
    float(c.replace("OLCI_Rrs_", ""))
    for c in RRS_FEATURES
])

if not np.all(np.diff(WAVES) > 0):
    raise ValueError(
        "Wavelengths must be in ascending order."
    )


required = [
    "ID",
    "Dataset_ID",
    "Site_name",
    "Latitude",
    "Longitude",
    "Region_ID"
] + TARGETS

for name, df in [
    ("train", tr),
    ("test", te)
]:
    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name}: missing columns {missing}"
        )

    if (
        df["ID"].isna().any()
        or df["ID"].astype(str).duplicated().any()
    ):
        raise ValueError(
            f"{name}: duplicate or missing IDs."
        )

    if df["Region_ID"].isna().any():
        raise ValueError(
            f"{name}: missing Region_ID."
        )

    for column in FEATURES + TARGETS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    model_inputs = df[FEATURES].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(model_inputs).all():
        raise ValueError(
            f"{name}: nonfinite OLCI model input values."
        )

    # Negative line heights and CI are valid. Apply Rrs-only checks
    # exclusively to the nine original reflectance bands.
    spectra = df[RRS_FEATURES].to_numpy(
        dtype=np.float64
    )

    if np.any(spectra < 0):
        raise ValueError(
            f"{name}: negative Rrs values."
        )

    high_rrs = int(
        np.sum(
            spectra.max(axis=1) > 0.1
        )
    )

    if high_rrs:
        warnings.warn(
            f"{name}: {high_rrs} high-Rrs observations. "
            "Not automatically deleted."
        )

    for target in TARGETS:
        flag_column = "Has_" + target

        if flag_column in df.columns:
            flags = pd.to_numeric(
                df[flag_column],
                errors="coerce"
            ).fillna(0).to_numpy()

            valid = (
                np.isfinite(df[target])
                & (df[target] > 0)
            )

            bad = (
                (flags == 1)
                & ~np.asarray(valid)
            )

            if bad.any():
                raise ValueError(
                    f"{name}: {bad.sum()} invalid "
                    f"{target} labels marked observed."
                )


# Check train/test observation overlap.
shared_ids = set(
    tr["ID"].astype(str)
) & set(
    te["ID"].astype(str)
)

if shared_ids:
    raise ValueError(
        "Training and test contain overlapping IDs."
    )


# Check identical raw OLCI spectra across splits.
# Engineered features are deterministic transformations of these bands.
sig_tr = pd.util.hash_pandas_object(
    tr[RRS_FEATURES].round(12),
    index=False
).to_numpy()

sig_te = pd.util.hash_pandas_object(
    te[RRS_FEATURES].round(12),
    index=False
).to_numpy()

shared_spectra = np.intersect1d(
    sig_tr,
    sig_te
)

if len(shared_spectra):
    raise ValueError(
        f"{len(shared_spectra)} spectral hashes "
        "occur in both training and testing."
    )


# Site overlap is audited but does not remove rows.
source_site_train = set(
    zip(
        tr["Dataset_ID"].astype(str).str.casefold(),
        tr["Site_name"].astype(str).str.casefold()
    )
)

source_site_test = set(
    zip(
        te["Dataset_ID"].astype(str).str.casefold(),
        te["Site_name"].astype(str).str.casefold()
    )
)

shared_sites = (
    source_site_train & source_site_test
)

if shared_sites:
    warnings.warn(
        f"{len(shared_sites)} shared source/site names. "
        "Test is observation-held-out, "
        "not entirely site-held-out."
    )


REGIONS = sorted(
    tr["Region_ID"].astype(str).unique().tolist()
)

if not set(
    te["Region_ID"].astype(str)
).issubset(set(REGIONS)):
    raise ValueError(
        "Independent test has an unknown region."
    )

X_DEV = tr[FEATURES].to_numpy(np.float32)
X_TEST = te[FEATURES].to_numpy(np.float32)


def label_matrix(df):
    values = np.column_stack([
        df[t].to_numpy(np.float64)
        for t in TARGETS
    ])

    observed = (
        np.isfinite(values)
        & (values > 0)
    )

    for j, target in enumerate(TARGETS):
        column = "Has_" + target

        if column in df.columns:
            flag = pd.to_numeric(
                df[column],
                errors="coerce"
            ).fillna(0).to_numpy()

            observed[:, j] &= (flag == 1)

    return values, observed


Y_DEV, OBS_DEV = label_matrix(tr)
Y_TEST, OBS_TEST = label_matrix(te)


# ================================================================
# 4. RUN IDENTITY AND REPRODUCIBILITY
# ================================================================

identity = {
    "code_version": CODE_VERSION,
    "train_sha256": file_digest(TRAIN_CSV),
    "test_sha256": file_digest(TEST_CSV),
    "features": FEATURES,
    "settings": {
        "seed": SEED,
        "ensemble": ENSEMBLE_SIZE,
        "max_epochs": MAX_EPOCHS,
        "final_trials": FINAL_TUNING_TRIALS,
        "outer_trials": OUTER_TUNING_TRIALS,
        "final_inner": FINAL_INNER_SPLITS,
        "outer_inner": OUTER_INNER_SPLITS
    }
}

manifest_file = OUT / "QC" / "Run_Identity.json"

# Check the run identity BEFORE writing any audit, model or Optuna files.
# A changed dataset must never reuse the previous run's results.
if OUT.exists() and any(OUT.iterdir()):
    previous = None
    if manifest_file.is_file():
        try:
            previous = json.loads(manifest_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            warnings.warn("Existing run identity is not valid JSON.")

    if previous != identity:
        if not ARCHIVE_PREVIOUS_RESULTS:
            raise RuntimeError(
                "Output contains a different or unidentified run. "
                "Move the old MDN folder or set ARCHIVE_PREVIOUS_RESULTS=True."
            )
        # Rename the entire old directory; never delete or overwrite it.
        archive = OUT.with_name(OUT.name + "_previous_run")
        suffix = 1
        while archive.exists():
            archive = OUT.with_name(OUT.name + f"_previous_run_{suffix}")
            suffix += 1
        OUT.rename(archive)
        print("Previous results preserved at:", archive)
    else:
        print("Matching run identity: resuming this 6810-row run.")

for folder in FOLDERS:
    (OUT / folder).mkdir(
        parents=True,
        exist_ok=True
    )

if not manifest_file.exists():
    manifest_file.write_text(
        json.dumps(identity, indent=2),
        encoding="utf-8"
    )

# Save this run's site audit only after the output directory is validated.
pd.DataFrame(
    sorted(shared_sites),
    columns=[
        "Dataset_ID_lower",
        "Site_name_lower"
    ]
).to_csv(
    OUT / "QC" / "Shared_Source_Site_Names_Audit.csv",
    index=False
)


# ================================================================
# 5. GROUPING FOR CROSS-VALIDATION
# ================================================================
#
# IMPORTANT:
# Coordinates are NOT model features.
#
# Grouping prevents repeated site measurements
# from appearing in both sides of CV folds.
# ================================================================

def site_groups(df, spectral_hash):
    n = len(df)
    parent = list(range(n))
    first = {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a = find(i)
        b = find(j)

        if a != b:
            parent[b] = a

    invalid = {
        "", "nan", "none",
        "unknown", "n/a", "na", "0"
    }

    datasets = (
        df["Dataset_ID"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
        .to_numpy()
    )

    sites = (
        df["Site_name"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
        .to_numpy()
    )

    lat = pd.to_numeric(
        df["Latitude"],
        errors="coerce"
    ).to_numpy()

    lon = pd.to_numeric(
        df["Longitude"],
        errors="coerce"
    ).to_numpy()

    for i in range(n):
        keys = [
            "spectrum:" + str(spectral_hash[i])
        ]

        if (
            datasets[i] not in invalid
            and sites[i] not in invalid
        ):
            keys.append(
                "site:"
                + datasets[i]
                + "|"
                + sites[i]
            )

        valid_coord = (
            np.isfinite(lat[i])
            and np.isfinite(lon[i])
            and abs(lat[i]) <= 90
            and abs(lon[i]) <= 180
            and (
                lat[i] != 0
                or lon[i] != 0
            )
        )

        if valid_coord:
            keys.append(
                f"coord:{lat[i]:.4f}|{lon[i]:.4f}"
            )

        for key in keys:
            if key in first:
                join(i, first[key])
            else:
                first[key] = i

    return np.asarray(
        [find(i) for i in range(n)],
        dtype=int
    )


GROUPS = site_groups(tr, sig_tr)

if len(np.unique(GROUPS)) < N_FOLDS:
    raise ValueError(
        "Insufficient independent groups for CV."
    )


audit = []

for split_name, df, observed in [
    ("Development", tr, OBS_DEV),
    ("Independent", te, OBS_TEST)
]:
    for j, target in enumerate(TARGETS):
        audit.append({
            "Split": split_name,
            "Target": target,
            "Total": len(df),
            "Valid_Label": int(
                observed[:, j].sum()
            ),
            "Max_Rrs_Over_0p1": int(
                (
                    df[RRS_FEATURES].max(axis=1)
                    > 0.1
                ).sum()
            )
        })

pd.DataFrame(audit).to_csv(
    OUT / "QC" / "Dataset_Audit.csv",
    index=False
)

pd.DataFrame({
    "Source_Row_Index": np.arange(len(tr)),
    "ID": tr["ID"],
    "Region_ID": tr["Region_ID"],
    "Site_Group": GROUPS
}).to_csv(
    OUT / "QC" / "Development_Site_Groups.csv",
    index=False
)


print("\nDATA VERIFICATION")
print("Development:", len(tr))
print("Independent:", len(te))
print("OLCI bands :", len(RRS_FEATURES))
print("Engineered :", len(ENGINEERED_FEATURES))
print("Model inputs:", len(FEATURES))
print("Regions    :", REGIONS)
print("Development labels:", OBS_DEV.sum(axis=0))
print("Independent labels:", OBS_TEST.sum(axis=0))
print("Complete training cases:", OBS_DEV.all(axis=1).sum())


# ================================================================
# 6. FULL-COVARIANCE GAUSSIAN MIXTURE MDN
# ================================================================

class GaussianMDN(nn.Module):

    def __init__(self, input_dim, output_dim, hp):
        super().__init__()

        self.d = output_dim
        self.k = int(hp["mixtures"])

        layers = []
        previous = input_dim

        for _ in range(int(hp["layers"])):
            width = int(hp["width"])

            layers.extend([
                nn.Linear(previous, width),
                nn.SiLU(),
                nn.Dropout(float(hp["dropout"]))
            ])

            previous = width

        self.backbone = nn.Sequential(*layers)

        self.whead = nn.Linear(
            previous,
            self.k
        )

        self.mhead = nn.Linear(
            previous,
            self.k * self.d
        )

        triangular_size = (
            self.d * (self.d + 1) // 2
        )

        self.lhead = nn.Linear(
            previous,
            self.k * triangular_size
        )

        triangular = torch.tril_indices(
            self.d,
            self.d,
            offset=0
        )

        self.register_buffer(
            "li", triangular[0]
        )

        self.register_buffer(
            "lj", triangular[1]
        )

    def forward(self, x):
        hidden = self.backbone(x)
        n = x.shape[0]

        log_weights = F.log_softmax(
            self.whead(hidden),
            dim=-1
        )

        # Stabilized standardized-log target means.
        means_raw = self.mhead(hidden).reshape(
            n, self.k, self.d
        )

        means = (
            6.0 * torch.tanh(means_raw / 6.0)
        )

        raw_lower = self.lhead(hidden).reshape(
            n, self.k, -1
        )

        lower = torch.zeros(
            n,
            self.k,
            self.d,
            self.d,
            device=x.device,
            dtype=x.dtype
        )

        # Bounded off-diagonal factors.
        lower[:, :, self.li, self.lj] = (
            2.0 * torch.tanh(raw_lower / 2.0)
        )

        diagonal = torch.arange(
            self.d,
            device=x.device
        )

        lower[:, :, diagonal, diagonal] = (
            F.softplus(
                lower[:, :, diagonal, diagonal]
            )
            .clamp(min=0.035, max=2.5)
            + 1e-3
        )

        return log_weights, means, lower


# ================================================================
# 7. MISSING-TARGET-AWARE MDN LOSS
# ================================================================

def masked_nll(outputs, z, mask):
    """
    Gaussian mixture marginal likelihood for
    observed target dimensions only.

    Joint MDN uses a full covariance matrix.

    Loss is normalized per observed dimension.
    """

    log_weights, means, lower = outputs

    covariance = (
        lower @ lower.transpose(-1, -2)
    )

    dimensions = z.shape[1]

    bit_pattern = (
        mask.long()
        * (
            2 ** torch.arange(
                dimensions,
                device=mask.device
            )
        )
    ).sum(dim=1)

    total = z.new_zeros(())
    count = 0

    for pattern in range(1, 2 ** dimensions):
        rows = torch.where(
            bit_pattern == pattern
        )[0]

        if rows.numel() == 0:
            continue

        columns = [
            j for j in range(dimensions)
            if pattern & (1 << j)
        ]

        mu = means[rows][:, :, columns]

        selected_covariance = (
            covariance[rows]
            [:, :, columns, :]
            [:, :, :, columns]
        )

        eye = torch.eye(
            len(columns),
            device=z.device,
            dtype=z.dtype
        )

        selected_covariance = (
            selected_covariance
            + 1e-6 * eye
        )

        distribution = (
            torch.distributions.MultivariateNormal(
                mu,
                covariance_matrix=selected_covariance
            )
        )

        log_probability = distribution.log_prob(
            z[rows][:, None, columns]
        )

        row_loss = (
            -torch.logsumexp(
                log_weights[rows] + log_probability,
                dim=1
            )
            / len(columns)
        )

        total += row_loss.sum()
        count += len(rows)

    if count == 0:
        raise RuntimeError(
            "No observed labels in batch."
        )

    return total / count


# ================================================================
# 8. TRAINING-ONLY NORMALIZATION
# ================================================================

def prepare_data(indices, target_names):
    indices = np.asarray(indices, dtype=int)

    X = X_DEV[indices]

    selected = [
        TARGETS.index(target)
        for target in target_names
    ]

    Y = Y_DEV[indices][:, selected]
    M = OBS_DEV[indices][:, selected]

    keep = M.any(axis=1)

    X = X[keep]
    Y = Y[keep]
    M = M[keep]

    if len(X) < MIN_LABELLED_TRAIN:
        raise ValueError(
            "Too few labelled training observations."
        )

    scaler = RobustScaler(
        quantile_range=(25, 75)
    ).fit(X)

    log_means = []
    log_stds = []

    for j, target in enumerate(target_names):
        values = np.log10(
            Y[M[:, j], j]
        )

        if len(values) < MIN_LABELLED_TRAIN:
            raise ValueError(
                f"Insufficient labels for {target}"
            )

        log_means.append(
            float(values.mean())
        )

        log_stds.append(
            float(max(values.std(), 1e-5))
        )

    return {
        "center": scaler.center_.tolist(),
        "scale": scaler.scale_.tolist(),
        "log_mu": log_means,
        "log_std": log_stds,
        "targets": list(target_names)
    }


def to_tensors(X, Y, M, pp, target_names):
    center = np.asarray(pp["center"])
    scale = np.asarray(pp["scale"])

    x_scaled = (
        X.astype(np.float64) - center
    ) / scale

    selected = [
        TARGETS.index(target)
        for target in target_names
    ]

    yy = Y[:, selected]
    mm = M[:, selected]

    z = np.zeros_like(
        yy,
        dtype=np.float64
    )

    for j in range(len(selected)):
        valid = mm[:, j]

        z[valid, j] = (
            np.log10(yy[valid, j])
            - pp["log_mu"][j]
        ) / pp["log_std"][j]

    return (
        torch.from_numpy(
            x_scaled.astype("float32")
        ).to(DEVICE),

        torch.from_numpy(
            z.astype("float32")
        ).to(DEVICE),

        torch.from_numpy(
            mm.astype("bool")
        ).to(DEVICE)
    )


# ================================================================
# 9. SINGLE MDN TRAINING
# ================================================================

def learn(
    indices,
    target_names,
    hp,
    seed,
    val_indices=None,
    fixed_epochs=None
):
    seed_all(seed)

    indices = np.asarray(
        indices,
        dtype=int
    )

    pp = prepare_data(
        indices,
        target_names
    )

    x, y, m = to_tensors(
        X_DEV[indices],
        Y_DEV[indices],
        OBS_DEV[indices],
        pp,
        target_names
    )

    good = m.any(dim=1)

    x = x[good]
    y = y[good]
    m = m[good]

    if val_indices is not None:
        val_indices = np.asarray(
            val_indices,
            dtype=int
        )

        vx, vy, vm = to_tensors(
            X_DEV[val_indices],
            Y_DEV[val_indices],
            OBS_DEV[val_indices],
            pp,
            target_names
        )

        valid = vm.any(dim=1)

        vx = vx[valid]
        vy = vy[valid]
        vm = vm[valid]

        if len(vx) < 10:
            raise ValueError(
                "Too few inner-validation observations."
            )

    network = GaussianMDN(
        len(FEATURES),
        len(target_names),
        hp
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=float(hp["lr"]),
        weight_decay=float(hp["weight_decay"])
    )

    batch_size = int(hp["batch_size"])

    total_epochs = int(
        fixed_epochs
        if fixed_epochs is not None
        else MAX_EPOCHS
    )

    best = float("inf")
    best_epoch = 0
    wait = 0
    best_state = None

    for epoch in range(1, total_epochs + 1):
        network.train()

        order = torch.randperm(
            len(x),
            device=DEVICE
        )

        for start in range(
            0, len(x), batch_size
        ):
            ix = order[start:start + batch_size]

            optimizer.zero_grad(
                set_to_none=True
            )

            loss = masked_nll(
                network(x[ix]),
                y[ix],
                m[ix]
            )

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Nonfinite loss at epoch {epoch}"
                )

            loss.backward()

            nn.utils.clip_grad_norm_(
                network.parameters(),
                5.0
            )

            optimizer.step()

        if val_indices is not None:
            network.eval()

            weighted = 0.0
            count = 0

            with torch.no_grad():
                for start in range(
                    0, len(vx), PRED_BATCH_SIZE
                ):
                    end = start + PRED_BATCH_SIZE
                    size = len(vx[start:end])

                    validation_loss = masked_nll(
                        network(vx[start:end]),
                        vy[start:end],
                        vm[start:end]
                    )

                    weighted += (
                        float(validation_loss) * size
                    )

                    count += size

            score = weighted / count

            if (
                np.isfinite(score)
                and score < best - 1e-4
            ):
                best = score
                best_epoch = epoch
                wait = 0

                best_state = {
                    k: v.cpu().clone()
                    for k, v
                    in network.state_dict().items()
                }

            else:
                wait += 1

            if (
                epoch >= MIN_EPOCHS
                and wait >= EARLY_STOP_PATIENCE
            ):
                break

    if val_indices is not None:
        if best_state is None:
            raise RuntimeError(
                "Inner validation did not converge."
            )

        network.load_state_dict(best_state)

        return (
            network,
            pp,
            float(best),
            int(best_epoch)
        )

    return (
        network,
        pp,
        None,
        total_epochs
    )


# ================================================================
# 10. INNER CV AND OPTUNA HYPERPARAMETER TUNING
# ================================================================

def inner_splits(indices, n_splits, seed):
    indices = np.asarray(indices, dtype=int)

    cv = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=seed
    )

    groups = GROUPS[indices]

    regions = (
        tr["Region_ID"]
        .iloc[indices]
        .astype(str)
        .to_numpy()
    )

    results = []

    for a, b in cv.split(
        np.zeros(len(indices)),
        regions,
        groups
    ):
        if set(groups[a]) & set(groups[b]):
            raise RuntimeError(
                "Site leakage in inner validation."
            )

        results.append(
            (indices[a], indices[b])
        )

        if len(results) >= n_splits:
            break

    return results


def hp_from_trial(trial):
    return {
        "layers": trial.suggest_int(
            "layers", 2, 5
        ),

        "width": trial.suggest_categorical(
            "width",
            [96, 128, 192, 256]
        ),

        "mixtures": trial.suggest_categorical(
            "mixtures",
            [3, 5]
        ),

        "dropout": trial.suggest_float(
            "dropout",
            0.0,
            0.20,
            step=0.05
        ),

        "lr": trial.suggest_float(
            "lr",
            1e-4,
            2e-3,
            log=True
        ),

        "weight_decay": trial.suggest_float(
            "weight_decay",
            1e-7,
            1e-3,
            log=True
        ),

        "batch_size": trial.suggest_categorical(
            "batch_size",
            [128, 256]
        )
    }


def tuning(
    indices,
    target_names,
    destination,
    trials,
    inner_count,
    seed
):
    destination = Path(destination)

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    folds = inner_splits(
        indices,
        inner_count,
        seed
    )

    database = (
        "sqlite:///"
        + (destination / "optuna.db").as_posix()
    )

    study = optuna.create_study(
        study_name="MDN",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(
            seed=seed
        ),
        storage=database,
        load_if_exists=True
    )

    def objective(trial):
        hp = hp_from_trial(trial)

        scores = []
        epochs = []

        for j, (a, b) in enumerate(folds):
            try:
                _, _, score, epoch = learn(
                    a,
                    target_names,
                    hp,
                    seed
                    + 1000 * trial.number
                    + 31 * j,
                    val_indices=b
                )

            except (
                RuntimeError,
                FloatingPointError,
                ValueError
            ) as error:
                trial.set_user_attr(
                    "error",
                    repr(error)[:350]
                )
                return float("inf")

            scores.append(score)
            epochs.append(epoch)

        chosen_epochs = int(
            np.clip(
                round(np.median(epochs)),
                MIN_EPOCHS,
                MAX_EPOCHS
            )
        )

        trial.set_user_attr(
            "selected_epochs",
            chosen_epochs
        )

        return float(np.mean(scores))

    completed = sum(
        t.state == optuna.trial.TrialState.COMPLETE
        for t in study.trials
    )

    if completed < trials:
        study.optimize(
            objective,
            n_trials=trials - completed,
            show_progress_bar=False,
            gc_after_trial=True
        )

    successful = [
        t for t in study.trials
        if (
            t.state
            == optuna.trial.TrialState.COMPLETE
            and np.isfinite(t.value)
        )
    ]

    if not successful:
        raise RuntimeError(
            f"No successful tuning trials: {destination}"
        )

    best = min(
        successful,
        key=lambda t: t.value
    )

    hp = dict(best.params)

    epochs = int(
        best.user_attrs["selected_epochs"]
    )

    pd.DataFrame([
        {
            "Trial": t.number,
            "Validation_NLL": t.value,
            "Selected_Epochs": t.user_attrs.get(
                "selected_epochs"
            ),
            **t.params
        }
        for t in successful
    ]).to_csv(
        destination / "All_Trials.csv",
        index=False
    )

    summary = {
        "best_hyperparameters": hp,
        "selected_epochs": epochs,
        "validation_nll_per_observed_label":
            float(best.value),
        "successful_trials": len(successful),
        "requested_trials": trials
    }

    (
        destination / "Best_Hyperparameters.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    return hp, epochs


# ================================================================
# 11. TEN-MEMBER MDN ENSEMBLE
# ================================================================

def fit_ensemble(
    indices,
    target_names,
    hp,
    epochs,
    destination,
    seed
):
    destination = Path(destination)

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    models = []

    for member in range(ENSEMBLE_SIZE):
        checkpoint_file = (
            destination
            / f"MDN_Member_{member + 1}.pt"
        )

        if checkpoint_file.exists():
            checkpoint = torch.load(
                checkpoint_file,
                map_location="cpu",
                weights_only=False
            )

            if (
                checkpoint["hp"] != hp
                or checkpoint["epochs"] != epochs
                or checkpoint["target_names"]
                != target_names
                or checkpoint.get("feature_names")
                != FEATURES
            ):
                raise RuntimeError(
                    "Checkpoint configuration mismatch."
                )

            network = GaussianMDN(
                len(FEATURES),
                len(target_names),
                hp
            ).to(DEVICE)

            network.load_state_dict(
                checkpoint["state_dict"]
            )

            pp = checkpoint["preprocessing"]

        else:
            network, pp, _, _ = learn(
                indices,
                target_names,
                hp,
                seed + 101 * member,
                fixed_epochs=epochs
            )

            torch.save({
                "state_dict": {
                    k: v.detach().cpu()
                    for k, v
                    in network.state_dict().items()
                },
                "hp": hp,
                "epochs": epochs,
                "preprocessing": pp,
                "target_names": target_names,
                "feature_names": FEATURES,
                "seed": seed + 101 * member
            }, checkpoint_file)

        network.eval()

        models.append(
            (network, pp)
        )

    return models


# ================================================================
# 12. MIXTURE PREDICTION QUANTILES
# ================================================================

def mixture_quantile(
    log_mu,
    log_sigma,
    weights,
    quantile
):
    lower = np.min(
        log_mu - 10 * log_sigma,
        axis=1
    )

    upper = np.max(
        log_mu + 10 * log_sigma,
        axis=1
    )

    for _ in range(50):
        middle = (lower + upper) / 2

        cdf = np.sum(
            weights * ndtr(
                (middle[:, None] - log_mu)
                / log_sigma
            ),
            axis=1
        )

        lower = np.where(
            cdf < quantile,
            middle,
            lower
        )

        upper = np.where(
            cdf >= quantile,
            middle,
            upper
        )

    log_result = (lower + upper) / 2

    if np.any(
        (log_result < -30)
        | (log_result > 30)
    ):
        warnings.warn(
            "Extreme predicted log10 quantile."
        )

    return np.power(
        10.0,
        np.clip(log_result, -30, 30)
    )


# ================================================================
# 13. ENSEMBLE PREDICTION AND PROBABILISTIC NLL
# ================================================================

def predict_ensemble(
    models,
    X,
    target_names,
    observed,
    obs_mask
):
    output = {
        t: {
            "P05": [],
            "P50": [],
            "P95": [],
            "RawNLL": [],
            "P50_MemberMedian": []
        }
        for t in target_names
    }

    for start in range(
        0, len(X), PRED_BATCH_SIZE
    ):
        stop = min(
            start + PRED_BATCH_SIZE,
            len(X)
        )

        all_weights = []
        all_means = []
        all_stds = []

        for network, pp in models:
            with torch.no_grad():
                xx = (
                    X[start:stop].astype(np.float64)
                    - np.asarray(pp["center"])
                ) / np.asarray(pp["scale"])

                log_weights, zmeans, lower = network(
                    torch.as_tensor(
                        xx,
                        dtype=torch.float32,
                        device=DEVICE
                    )
                )

                all_weights.append(
                    np.exp(
                        log_weights.cpu().numpy()
                    ) / len(models)
                )

                all_means.append(
                    zmeans.cpu().numpy()
                    * np.asarray(
                        pp["log_std"]
                    )[None, None, :]
                    + np.asarray(
                        pp["log_mu"]
                    )[None, None, :]
                )

                standardized_stds = (
                    (lower ** 2)
                    .sum(dim=-1)
                    .sqrt()
                    .cpu()
                    .numpy()
                )

                all_stds.append(
                    np.maximum(
                        standardized_stds
                        * np.asarray(
                            pp["log_std"]
                        )[None, None, :],
                        1e-6
                    )
                )

        weights = np.concatenate(
            all_weights,
            axis=1
        )

        means = np.concatenate(
            all_means,
            axis=1
        )

        stds = np.concatenate(
            all_stds,
            axis=1
        )

        weights = (
            weights
            / weights.sum(axis=1, keepdims=True)
        )

        for j, target in enumerate(target_names):
            mu = means[:, :, j]
            sigma = stds[:, :, j]

            p05 = mixture_quantile(
                mu, sigma, weights, 0.05
            )

            p50 = mixture_quantile(
                mu, sigma, weights, 0.50
            )

            p95 = mixture_quantile(
                mu, sigma, weights, 0.95
            )

            nll = np.full(
                stop - start,
                np.nan
            )

            target_index = TARGETS.index(target)

            truth = observed[
                start:stop,
                target_index
            ]

            valid = obs_mask[
                start:stop,
                target_index
            ]

            if valid.any():
                values = truth[valid]

                log_probability = logsumexp(
                    np.log(
                        np.maximum(
                            weights[valid],
                            1e-30
                        )
                    )
                    + norm.logpdf(
                        np.log10(values)[:, None],
                        loc=mu[valid],
                        scale=sigma[valid]
                    ),
                    axis=1
                )

                # Change-of-variable Jacobian.
                nll[valid] = (
                    -log_probability
                    + np.log(
                        np.log(10.0) * values
                    )
                )

            # Alternative ensemble estimator:
            # median of individual MDN medians.
            member_medians = []

            mixture_count = models[0][0].k

            for member in range(len(models)):
                s = member * mixture_count
                e = s + mixture_count

                member_weights = weights[:, s:e]

                member_weights = (
                    member_weights
                    / member_weights.sum(
                        axis=1,
                        keepdims=True
                    )
                )

                member_medians.append(
                    mixture_quantile(
                        mu[:, s:e],
                        sigma[:, s:e],
                        member_weights,
                        0.50
                    )
                )

            member_median = np.median(
                np.stack(
                    member_medians,
                    axis=0
                ),
                axis=0
            )

            values = {
                "P05": p05,
                "P50": p50,
                "P95": p95,
                "RawNLL": nll,
                "P50_MemberMedian": member_median
            }

            for key, array in values.items():
                output[target][key].append(array)

    return {
        target: {
            key: np.concatenate(arrays)
            for key, arrays in data.items()
        }
        for target, data in output.items()
    }


# ================================================================
# 14. COMPLETE MODEL ACCURACY METRICS
# ================================================================

def calc_metrics(
    df,
    target,
    model_name,
    stage,
    subset
):
    obs = np.asarray(
        df[f"{target}_Observed"],
        dtype=float
    )

    pred = np.asarray(
        df[f"{target}_P50"],
        dtype=float
    )

    lower = np.asarray(
        df[f"{target}_P05"],
        dtype=float
    )

    upper = np.asarray(
        df[f"{target}_P95"],
        dtype=float
    )

    valid = (
        np.isfinite(obs)
        & (obs > 0)
        & np.isfinite(pred)
        & (pred > 0)
        & np.isfinite(lower)
        & np.isfinite(upper)
    )

    invalid_count = (
        int(np.count_nonzero(
            np.isfinite(obs) & (obs > 0)
        ))
        - int(np.count_nonzero(valid))
    )

    obs = obs[valid]
    pred = pred[valid]
    lower = lower[valid]
    upper = upper[valid]

    result = {
        "Stage": stage,
        "Model": model_name,
        "Target": target,
        "Subset": str(subset),
        "N": len(obs),
        "Invalid_Predictions": invalid_count
    }

    fields = [
        "R2",
        "RMSE",
        "MAE",
        "R2_log10",
        "RMSE_log10",
        "MdSA_pct",
        "MdSR_pct",
        "SSPB_pct",
        "RMSLD",
        "RMSLE_ln",
        "RMSLE_log10",
        "Slope_raw",
        "Slope_log10",
        "Bias_raw",
        "Bias_log10",
        "PI90_Coverage_pct",
        "PI90_MeanWidth",
        "Mean_RawNLL"
    ]

    if len(obs) == 0:
        return {
            **result,
            **{
                field: np.nan
                for field in fields
            }
        }

    log_obs = np.log10(obs)
    log_pred = np.log10(pred)

    log_ratio = np.log(
        pred / obs
    )

    median_ratio = float(
        np.median(log_ratio)
    )

    nll = pd.to_numeric(
        df.loc[
            valid,
            f"{target}_RawNLL"
        ],
        errors="coerce"
    ).to_numpy()

    mdsa = float(
        100 * np.expm1(
            np.median(
                np.abs(log_ratio)
            )
        )
    )

    result.update({
        "R2": (
            float(r2_score(obs, pred))
            if len(obs) > 1
            else np.nan
        ),

        "RMSE": float(
            np.sqrt(
                mean_squared_error(
                    obs, pred
                )
            )
        ),

        "MAE": float(
            mean_absolute_error(
                obs, pred
            )
        ),

        "R2_log10": (
            float(
                r2_score(
                    log_obs,
                    log_pred
                )
            )
            if len(obs) > 1
            else np.nan
        ),

        "RMSE_log10": float(
            np.sqrt(
                np.mean(
                    (log_pred - log_obs) ** 2
                )
            )
        ),

        "MdSA_pct": mdsa,
        "MdSR_pct": mdsa,

        "SSPB_pct": float(
            100
            * np.sign(median_ratio)
            * np.expm1(
                abs(median_ratio)
            )
        ),

        "RMSLD": float(
            np.sqrt(
                np.mean(
                    (
                        np.log1p(pred)
                        - np.log1p(obs)
                    ) ** 2
                )
            )
        ),

        "RMSLE_ln": float(
            np.sqrt(
                np.mean(
                    (
                        np.log(pred)
                        - np.log(obs)
                    ) ** 2
                )
            )
        ),

        "RMSLE_log10": float(
            np.sqrt(
                np.mean(
                    (log_pred - log_obs) ** 2
                )
            )
        ),

        "Slope_raw": (
            float(
                np.polyfit(
                    obs, pred, 1
                )[0]
            )
            if (
                len(obs) > 2
                and np.std(obs) > 0
            )
            else np.nan
        ),

        "Slope_log10": (
            float(
                np.polyfit(
                    log_obs, log_pred, 1
                )[0]
            )
            if (
                len(obs) > 2
                and np.std(log_obs) > 0
            )
            else np.nan
        ),

        "Bias_raw": float(
            np.mean(pred - obs)
        ),

        "Bias_log10": float(
            np.mean(log_pred - log_obs)
        ),

        "PI90_Coverage_pct": float(
            100 * np.mean(
                (obs >= lower)
                & (obs <= upper)
            )
        ),

        "PI90_MeanWidth": float(
            np.mean(upper - lower)
        ),

        "Mean_RawNLL": (
            float(
                np.mean(
                    nll[np.isfinite(nll)]
                )
            )
            if np.isfinite(nll).any()
            else np.nan
        )
    })

    return result


# ================================================================
# 15. OBSERVATION-LEVEL PREDICTION DATAFRAME
# ================================================================

def prediction_frame(
    source_df,
    row_indices,
    target_names,
    predictions
):
    source = (
        source_df.iloc[row_indices]
        .reset_index(drop=True)
    )

    columns = [
        "ID",
        "Dataset_ID",
        "Region_ID",
        "Region_Name",
        "Site_name",
        "Latitude",
        "Longitude"
    ]

    columns = [
        c for c in columns
        if c in source.columns
    ]

    output = source[columns].copy()

    output.insert(
        0,
        "Source_Row_Index",
        np.asarray(
            row_indices,
            dtype=int
        )
    )

    for target in target_names:
        truth = pd.to_numeric(
            source[target],
            errors="coerce"
        ).to_numpy(np.float64)

        flag_column = "Has_" + target

        if flag_column in source.columns:
            flags = pd.to_numeric(
                source[flag_column],
                errors="coerce"
            ).fillna(0).to_numpy()

            valid = (
                (flags == 1)
                & np.isfinite(truth)
                & (truth > 0)
            )

        else:
            valid = (
                np.isfinite(truth)
                & (truth > 0)
            )

        output[
            target + "_Observed"
        ] = np.where(
            valid,
            truth,
            np.nan
        )

        for field in [
            "P05",
            "P50",
            "P95",
            "RawNLL",
            "P50_MemberMedian"
        ]:
            output[
                f"{target}_{field}"
            ] = predictions[target][field]

    return output


# ================================================================
# 16. STAGE SUMMARY TABLES
# ================================================================

def save_stage_table(
    predictions,
    stage,
    folder,
    regional=False,
    folds=False
):
    pooled = []
    regional_rows = []
    fold_rows = []

    for model_name, df in predictions.items():
        for target in EXPERIMENTS[model_name]:
            pooled.append(
                calc_metrics(
                    df,
                    target,
                    model_name,
                    stage,
                    "ALL"
                )
            )

            if regional:
                for region, subset in df.groupby(
                    "Region_ID",
                    dropna=False
                ):
                    regional_rows.append(
                        calc_metrics(
                            subset,
                            target,
                            model_name,
                            stage,
                            region
                        )
                    )

            if folds and "Fold" in df.columns:
                for fold, subset in df.groupby("Fold"):
                    fold_rows.append(
                        calc_metrics(
                            subset,
                            target,
                            model_name,
                            stage,
                            f"Fold_{fold}"
                        )
                    )

    main_table = pd.DataFrame(pooled)

    main_table.to_csv(
        folder / "Main_Pooled_Metrics.csv",
        index=False
    )

    if regional:
        pd.DataFrame(
            regional_rows
        ).to_csv(
            folder / "Regional_Metrics.csv",
            index=False
        )

    if folds:
        fold_table = pd.DataFrame(fold_rows)

        fold_table.to_csv(
            folder / "Fold_Metrics.csv",
            index=False
        )

        numeric_columns = [
            c for c in fold_table.columns
            if c not in [
                "Stage",
                "Model",
                "Target",
                "Subset"
            ]
        ]

        fold_table.groupby(
            ["Model", "Target"]
        )[numeric_columns].agg(
            ["mean", "std"]
        ).to_csv(
            folder / "Fold_Mean_SD.csv"
        )

    return main_table


# ================================================================
# 17. REGIONAL MDN ACCURACY HEATMAP
# ================================================================

def draw_regional_mdsa_heatmap(
    regional_metrics,
    stage
):
    data = pd.DataFrame(regional_metrics)

    if data.empty:
        return

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16, 4.2),
        constrained_layout=True
    )

    for ax, target in zip(
        axes,
        TARGETS
    ):
        values = np.full(
            (2, len(REGIONS)),
            np.nan
        )

        counts = np.zeros(
            (2, len(REGIONS)),
            dtype=int
        )

        for j, model_name in enumerate([
            "Individual_" + target,
            "Joint_PartialLabels"
        ]):
            for k, region in enumerate(REGIONS):
                subset = data[
                    (data["Model"] == model_name)
                    & (data["Target"] == target)
                    & (
                        data["Subset"].astype(str)
                        == region
                    )
                ]

                if len(subset):
                    values[j, k] = float(
                        subset["MdSA_pct"].iloc[0]
                    )

                    counts[j, k] = int(
                        subset["N"].iloc[0]
                    )

        ax.imshow(
            np.ma.masked_invalid(values),
            cmap="viridis_r",
            vmin=0,
            vmax=150,
            aspect="auto"
        )

        ax.set_title(
            target + " — MdSA (%)"
        )

        ax.set_xticks(
            range(len(REGIONS)),
            REGIONS
        )

        ax.set_yticks(
            [0, 1],
            ["Individual", "Joint"]
        )

        for j in range(2):
            for k in range(len(REGIONS)):
                value = values[j, k]

                label = (
                    f"{value:.0f}%"
                    if np.isfinite(value)
                    else "NA"
                )

                ax.text(
                    k, j,
                    f"{label}\nN={counts[j, k]}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=(
                        "white"
                        if (
                            np.isfinite(value)
                            and value > 80
                        )
                        else "black"
                    )
                )

    fig.savefig(
        OUT / "Figures"
        / f"{stage}_Regional_MdSA_Heatmap.png",
        dpi=240,
        bbox_inches="tight"
    )

    plt.close(fig)


# ================================================================
# 18. JOINT VS INDIVIDUAL — SAME OBSERVATIONS
# ================================================================

def compare_joint(
    predictions,
    stage,
    folder
):
    joint = predictions[
        "Joint_PartialLabels"
    ]

    results = []

    complete_ids = set(
        joint.loc[
            joint[
                [
                    t + "_Observed"
                    for t in TARGETS
                ]
            ].notna().all(axis=1),
            "Source_Row_Index"
        ]
    )

    for target in TARGETS:
        individual = predictions[
            "Individual_" + target
        ]

        columns = [
            "Source_Row_Index",
            f"{target}_Observed",
            f"{target}_P05",
            f"{target}_P50",
            f"{target}_P95",
            f"{target}_RawNLL"
        ]

        merged = individual[columns].merge(
            joint[columns],
            on="Source_Row_Index",
            suffixes=("_ind", "_joint"),
            validate="one_to_one"
        )

        for comparison in [
            "TargetAvailable",
            "ThreeTargetsObserved"
        ]:
            if comparison == "ThreeTargetsObserved":
                selected = merged[
                    merged["Source_Row_Index"].isin(
                        complete_ids
                    )
                ]
            else:
                selected = merged

            for model_name, suffix in [
                ("Individual_" + target, "ind"),
                ("Joint_PartialLabels", "joint")
            ]:
                comparison_df = pd.DataFrame({
                    f"{target}_{field}":
                        selected[
                            f"{target}_{field}_{suffix}"
                        ]
                    for field in [
                        "Observed",
                        "P05",
                        "P50",
                        "P95",
                        "RawNLL"
                    ]
                })

                results.append(
                    calc_metrics(
                        comparison_df,
                        target,
                        model_name,
                        stage,
                        comparison
                    )
                )

    pd.DataFrame(results).to_csv(
        folder
        / f"{stage}_Joint_vs_Individual_SameObservations.csv",
        index=False
    )


# ================================================================
# 19. EXTREME PREDICTION DIAGNOSTICS
# ================================================================

def save_error_diagnostics(
    predictions,
    stage
):
    """
    Identify observations that dominate squared error.

    This is diagnostic only.
    No observations are deleted.
    """

    pieces = []

    for model_name, df in predictions.items():
        for target in EXPERIMENTS[model_name]:
            obs = pd.to_numeric(
                df[f"{target}_Observed"],
                errors="coerce"
            ).to_numpy(float)

            pred = pd.to_numeric(
                df[f"{target}_P50"],
                errors="coerce"
            ).to_numpy(float)

            valid = (
                np.isfinite(obs)
                & (obs > 0)
                & np.isfinite(pred)
                & (pred > 0)
            )

            if not valid.any():
                continue

            columns = [
                c for c in [
                    "ID",
                    "Dataset_ID",
                    "Region_ID",
                    "Site_name",
                    "Fold",
                    "Held_Out_Region",
                    "Source_Row_Index"
                ]
                if c in df.columns
            ]

            result = df.loc[
                valid,
                columns
            ].copy()

            result["Stage"] = stage
            result["Model"] = model_name
            result["Target"] = target

            result["Observed"] = obs[valid]
            result["P50"] = pred[valid]

            result["Abs_Error"] = np.abs(
                pred[valid] - obs[valid]
            )

            result["Squared_Error"] = (
                pred[valid] - obs[valid]
            ) ** 2

            result["Abs_Log10_Error"] = np.abs(
                np.log10(pred[valid])
                - np.log10(obs[valid])
            )

            total_squared_error = float(
                result["Squared_Error"].sum()
            )

            result["Squared_Error_Share_pct"] = (
                100 * result["Squared_Error"]
                / max(total_squared_error, 1e-300)
            )

            result["P50_MemberMedian"] = (
                pd.to_numeric(
                    df.loc[
                        valid,
                        f"{target}_P50_MemberMedian"
                    ],
                    errors="coerce"
                ).to_numpy(float)
            )

            result["Mixture_vs_MemberMedian_Ratio"] = (
                result["P50"]
                / np.maximum(
                    result["P50_MemberMedian"],
                    1e-300
                )
            )

            result = result.sort_values(
                "Squared_Error",
                ascending=False
            ).head(50)

            pieces.append(result)

    if pieces:
        pd.concat(
            pieces,
            ignore_index=True
        ).to_csv(
            OUT / "Diagnostics"
            / f"{stage}_Top50_Squared_Errors.csv",
            index=False
        )


# ================================================================
# 20. TRAIN AND EVALUATE ONE VALIDATION PARTITION
# ================================================================

def run_partition(
    stage,
    model_name,
    target_names,
    training_indices,
    evaluation_indices,
    evaluation_source,
    destination,
    hp=None,
    epochs=None,
    nested=False,
    seed=42,
    region_label=None
):
    destination = Path(destination)

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    prediction_file = (
        destination / "Predictions.csv"
    )

    # Resume previously completed partitions.
    if prediction_file.is_file():
        return pd.read_csv(
            prediction_file,
            low_memory=False
        )

    training_indices = np.asarray(
        training_indices,
        dtype=int
    )

    evaluation_indices = np.asarray(
        evaluation_indices,
        dtype=int
    )

    if nested:
        hp, epochs = tuning(
            training_indices,
            target_names,
            destination / "Inner_Tuning",
            OUTER_TUNING_TRIALS,
            OUTER_INNER_SPLITS,
            seed
        )

    elif hp is None or epochs is None:
        raise ValueError(
            "Final model parameters not supplied."
        )

    ensemble = fit_ensemble(
        training_indices,
        target_names,
        hp,
        int(epochs),
        destination / "Model",
        seed
    )

    if evaluation_source == "Development":
        X = X_DEV[evaluation_indices]
        Y = Y_DEV[evaluation_indices]
        M = OBS_DEV[evaluation_indices]
        source = tr

    elif evaluation_source == "Independent":
        X = X_TEST[evaluation_indices]
        Y = Y_TEST[evaluation_indices]
        M = OBS_TEST[evaluation_indices]
        source = te

    else:
        raise ValueError(
            "Unknown evaluation source."
        )

    predictions = predict_ensemble(
        ensemble,
        X,
        target_names,
        Y,
        M
    )

    result = prediction_frame(
        source,
        evaluation_indices,
        target_names,
        predictions
    )

    if stage == "5Fold":
        result["Fold"] = int(region_label)

    if stage == "LORO":
        result["Held_Out_Region"] = str(
            region_label
        )

    result.to_csv(
        prediction_file,
        index=False,
        float_format="%.12g"
    )

    return result


print("\nCELL 1 COMPLETE")
print("All MDN V6 functions have been defined.")

# ================================================================
# MDN V6 — EXECUTE ALL FOUR EXPERIMENTAL STAGES
#
# 
# ================================================================


# ================================================================
# STAGE 1 — HYPERPARAMETER OPTIMIZATION
# ================================================================

print("\n" + "=" * 80)
print("STAGE 1 — DEVELOPMENT HYPERPARAMETER OPTIMIZATION")
print("=" * 80)

BEST = {}

for model_number, (
    model_name,
    target_names
) in enumerate(EXPERIMENTS.items()):

    print(
        f"\nOptimizing {model_name} "
        f"({FINAL_TUNING_TRIALS} trials)"
    )

    hp, epochs = tuning(
        indices=np.arange(len(tr)),
        target_names=target_names,
        destination=(
            OUT
            / "Hyperparameter_Search"
            / model_name
        ),
        trials=FINAL_TUNING_TRIALS,
        inner_count=FINAL_INNER_SPLITS,
        seed=SEED + model_number * 1000
    )

    BEST[model_name] = {
        "hyperparameters": hp,
        "epochs": epochs
    }

(
    OUT
    / "Hyperparameter_Search"
    / "Final_Model_Configurations.json"
).write_text(
    json.dumps(BEST, indent=2),
    encoding="utf-8"
)

print("\nStage 1 completed.")


# ================================================================
# STAGE 2 — NESTED SITE-GROUPED FIVE-FOLD CROSS-VALIDATION
# MDN V6 — CORRECTED VERSION
# ================================================================

if RUN_5FOLD:

    print("\n" + "=" * 80)
    print("STAGE 2 — FIVE-FOLD CROSS-VALIDATION")
    print("=" * 80)

    # ------------------------------------------------------------
    # 2.1 CREATE SITE-GROUPED FIVE-FOLD SPLITS
    # ------------------------------------------------------------

    cv = StratifiedGroupKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    fold_assignments = np.full(
        len(tr),
        -1,
        dtype=int
    )

    fold_pairs = []

    for fold, (training_idx, testing_idx) in enumerate(
        cv.split(
            X_DEV,
            tr["Region_ID"].astype(str),
            GROUPS
        ),
        start=1
    ):

        training_groups = set(
            GROUPS[training_idx]
        )

        testing_groups = set(
            GROUPS[testing_idx]
        )

        if training_groups & testing_groups:
            raise RuntimeError(
                f"Site leakage detected in fold {fold}."
            )

        fold_assignments[testing_idx] = fold

        # Each tuple contains THREE elements.
        fold_pairs.append(
            (
                fold,
                training_idx,
                testing_idx
            )
        )

        print(
            f"Fold {fold}: "
            f"Train={len(training_idx)}, "
            f"Validation={len(testing_idx)}"
        )

    if np.any(fold_assignments < 0):
        raise RuntimeError(
            "Some observations have no CV fold."
        )

    # Save observation-level fold assignments.
    pd.DataFrame({
        "ID": tr["ID"],
        "Region_ID": tr["Region_ID"],
        "Site_Group": GROUPS,
        "CV_Fold": fold_assignments
    }).to_csv(
        OUT
        / "5Fold"
        / "SiteGrouped_Fold_Assignments.csv",
        index=False
    )

    print("\nFold assignments saved successfully.")

    # ------------------------------------------------------------
    # 2.2 TRAIN ALL FOUR MDN CONFIGURATIONS
    # ------------------------------------------------------------

    cv_predictions = {}

    for model_number, (
        model_name,
        target_names
    ) in enumerate(EXPERIMENTS.items()):

        print("\n" + "-" * 80)
        print(f"MODEL: {model_name}")
        print(f"TARGETS: {target_names}")
        print(f"ENSEMBLE MEMBERS: {ENSEMBLE_SIZE}")
        print("-" * 80)

        pieces = []

        # CORRECTED: Unpack all three elements directly.
        for fold, training_idx, testing_idx in fold_pairs:

            print(
                f"\n{model_name}: "
                f"Fold {fold}/{N_FOLDS}"
            )

            # Nested tuning is performed using
            # only this fold's training observations.
            #
            # The outer validation fold is never
            # used for hyperparameter selection.

            result = run_partition(
                stage="5Fold",
                model_name=model_name,
                target_names=target_names,
                training_indices=training_idx,
                evaluation_indices=testing_idx,
                evaluation_source="Development",
                destination=(
                    OUT
                    / "5Fold"
                    / model_name
                    / f"Fold_{fold}"
                ),
                nested=True,
                seed=(
                    SEED
                    + model_number * 10000
                    + fold * 100
                ),
                region_label=fold
            )

            pieces.append(result)

            print(
                f"Completed {model_name}, "
                f"Fold {fold}"
            )

        # --------------------------------------------------------
        # 2.3 COMBINE OUT-OF-FOLD PREDICTIONS
        # --------------------------------------------------------

        pooled = (
            pd.concat(
                pieces,
                ignore_index=True
            )
            .sort_values("Source_Row_Index")
            .reset_index(drop=True)
        )

        # Every development observation must receive
        # exactly one out-of-fold prediction.

        if len(pooled) != len(tr):
            raise RuntimeError(
                f"{model_name}: Expected {len(tr)} "
                f"OOF predictions, found {len(pooled)}."
            )

        if pooled["Source_Row_Index"].duplicated().any():
            raise RuntimeError(
                f"{model_name}: Duplicate OOF "
                "prediction indices detected."
            )

        if (
            set(pooled["Source_Row_Index"].astype(int))
            != set(range(len(tr)))
        ):
            raise RuntimeError(
                f"{model_name}: Incorrect OOF row coverage."
            )

        # Save all predictions, including:
        # Observed values
        # Predicted P05, P50, P95
        # Individual-member median
        # Raw probabilistic NLL
        # IDs, sites, regions, folds

        prediction_path = (
            OUT
            / "5Fold"
            / model_name
            / "pooled_OOF_predictions.csv"
        )

        pooled.to_csv(
            prediction_path,
            index=False
        )

        cv_predictions[model_name] = pooled

        print(
            f"\nSaved pooled predictions: "
            f"{prediction_path}"
        )

    # ------------------------------------------------------------
    # 2.4 DETECT EXTREME PREDICTION ERRORS
    # ------------------------------------------------------------

    print("\nAnalyzing prediction instability...")

    save_error_diagnostics(
        cv_predictions,
        "5Fold"
    )

    # Saves:
    # Diagnostics/5Fold_Top50_Squared_Errors.csv

    # ------------------------------------------------------------
    # 2.5 CALCULATE ALL ACCURACY METRICS
    # ------------------------------------------------------------

    print("\nCalculating five-fold accuracy metrics...")

    cv_main = save_stage_table(
        predictions=cv_predictions,
        stage="5Fold",
        folder=OUT / "5Fold",
        regional=False,
        folds=True
    )

    # Saves:
    # 5Fold/Main_Pooled_Metrics.csv
    # 5Fold/Fold_Metrics.csv
    # 5Fold/Fold_Mean_SD.csv

    # ------------------------------------------------------------
    # 2.6 INDIVIDUAL VS JOINT COMPARISON
    # ------------------------------------------------------------

    print("\nComparing individual and joint MDNs...")

    compare_joint(
        cv_predictions,
        "5Fold",
        OUT / "Comparisons"
    )

    # Saves:
    # Comparisons/
    # 5Fold_Joint_vs_Individual_SameObservations.csv

    # ------------------------------------------------------------
    # 2.7 PRINT MAIN FIVE-FOLD RESULTS
    # ------------------------------------------------------------

    print("\n" + "=" * 80)
    print("FIVE-FOLD CROSS-VALIDATION RESULTS")
    print("=" * 80)

    display_columns = [
        "Model",
        "Target",
        "N",
        "R2",
        "R2_log10",
        "RMSE",
        "RMSE_log10",
        "MAE",
        "MdSA_pct",
        "SSPB_pct",
        "PI90_Coverage_pct",
        "PI90_MeanWidth"
    ]

    print(
        cv_main[
            display_columns
        ].to_string(index=False)
    )

    print("\nStage 2 completed successfully.")
    print(
        "Results saved to:",
        OUT / "5Fold"
    )

else:

    print(
        "Stage 2 skipped because RUN_5FOLD=False."
    )







# ================================================================
# STAGE 3 — NESTED LEAVE-ONE-REGION-OUT (LORO)
# ================================================================

if RUN_LORO:

    print("\n" + "=" * 80)
    print("STAGE 3 — GEOGRAPHIC LORO")
    print("=" * 80)

    loro_predictions = {}

    region_array = (
        tr["Region_ID"]
        .astype(str)
        .to_numpy()
    )

    for model_number, (
        model_name,
        target_names
    ) in enumerate(EXPERIMENTS.items()):

        pieces = []

        for region_number, region in enumerate(
            REGIONS,
            start=1
        ):

            testing_idx = np.where(
                region_array == region
            )[0]

            training_idx = np.where(
                region_array != region
            )[0]

            if region in set(
                region_array[training_idx]
            ):
                raise RuntimeError(
                    "Geographic leakage in LORO."
                )

            print(
                f"{model_name}: Held-out {region}, "
                f"N={len(testing_idx)}"
            )

            result = run_partition(
                stage="LORO",
                model_name=model_name,
                target_names=target_names,
                training_indices=training_idx,
                evaluation_indices=testing_idx,
                evaluation_source="Development",
                destination=(
                    OUT / "LORO"
                    / model_name
                    / region
                ),
                nested=True,
                seed=(
                    SEED
                    + model_number * 10000
                    + region_number * 100
                ),
                region_label=region
            )

            pieces.append(result)

        pooled = (
            pd.concat(
                pieces,
                ignore_index=True
            )
            .sort_values("Source_Row_Index")
        )

        if (
            len(pooled) != len(tr)
            or pooled[
                "Source_Row_Index"
            ].duplicated().any()
        ):
            raise RuntimeError(
                "Incorrect LORO prediction coverage."
            )

        pooled.to_csv(
            OUT / "LORO"
            / model_name
            / "pooled_LORO_predictions.csv",
            index=False
        )

        loro_predictions[model_name] = pooled

    save_error_diagnostics(
        loro_predictions,
        "LORO"
    )

    loro_main = save_stage_table(
        predictions=loro_predictions,
        stage="LORO",
        folder=OUT / "LORO",
        regional=True,
        folds=False
    )

    compare_joint(
        loro_predictions,
        "LORO",
        OUT / "Comparisons"
    )

    regional = pd.read_csv(
        OUT / "LORO"
        / "Regional_Metrics.csv"
    )

    draw_regional_mdsa_heatmap(
        regional,
        "LORO"
    )

    print("\nLORO ACCURACY")
    print(
        loro_main[
            [
                "Model",
                "Target",
                "N",
                "R2",
                "R2_log10",
                "RMSE",
                "MAE",
                "MdSA_pct",
                "SSPB_pct"
            ]
        ].to_string(index=False)
    )


# ================================================================
# STAGE 4 — INDEPENDENT TEST
# ================================================================

if RUN_INDEPENDENT:

    print("\n" + "=" * 80)
    print("STAGE 4 — INDEPENDENT TEST")
    print("=" * 80)

    independent_predictions = {}

    for model_number, (
        model_name,
        target_names
    ) in enumerate(EXPERIMENTS.items()):

        print(
            f"\nFinal training: {model_name}"
        )

        configuration = BEST[model_name]

        result = run_partition(
            stage="Independent_Test",
            model_name=model_name,
            target_names=target_names,
            training_indices=np.arange(len(tr)),
            evaluation_indices=np.arange(len(te)),
            evaluation_source="Independent",
            destination=(
                OUT
                / "Independent_Test"
                / model_name
            ),
            hp=configuration["hyperparameters"],
            epochs=configuration["epochs"],
            nested=False,
            seed=(
                SEED
                + model_number * 10000
                + 987
            )
        )

        result.to_csv(
            OUT / "Independent_Test"
            / model_name
            / "independent_predictions.csv",
            index=False
        )

        independent_predictions[
            model_name
        ] = result

    save_error_diagnostics(
        independent_predictions,
        "Independent_Test"
    )

    independent_main = save_stage_table(
        predictions=independent_predictions,
        stage="Independent_Test",
        folder=OUT / "Independent_Test",
        regional=True
    )

    compare_joint(
        independent_predictions,
        "Independent_Test",
        OUT / "Comparisons"
    )

    regional = pd.read_csv(
        OUT / "Independent_Test"
        / "Regional_Metrics.csv"
    )

    draw_regional_mdsa_heatmap(
        regional,
        "Independent_Test"
    )

    print("\nINDEPENDENT TEST ACCURACY")
    print(
        independent_main[
            [
                "Model",
                "Target",
                "N",
                "R2",
                "R2_log10",
                "RMSE",
                "RMSE_log10",
                "MAE",
                "MdSA_pct",
                "SSPB_pct",
                "PI90_Coverage_pct"
            ]
        ].to_string(index=False)
    )

    # ------------------------------------------------------------
    # Publication figure: individual vs joint
    # using exactly the same complete-case observations.
    # ------------------------------------------------------------

    joint = independent_predictions[
        "Joint_PartialLabels"
    ]

    complete_ids = set(
        joint.loc[
            joint[
                [
                    t + "_Observed"
                    for t in TARGETS
                ]
            ].notna().all(axis=1),
            "Source_Row_Index"
        ]
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 4.6)
    )

    for ax, target in zip(
        axes,
        TARGETS
    ):
        individual = independent_predictions[
            "Individual_" + target
        ]

        merged = individual.merge(
            joint[
                [
                    "Source_Row_Index",
                    target + "_P50"
                ]
            ],
            on="Source_Row_Index",
            suffixes=(
                "_individual",
                "_joint"
            )
        )

        merged = merged[
            merged["Source_Row_Index"].isin(
                complete_ids
            )
        ]

        truth = merged[
            target + "_Observed"
        ].to_numpy()

        pred_individual = merged[
            target + "_P50_individual"
        ].to_numpy()

        pred_joint = merged[
            target + "_P50_joint"
        ].to_numpy()

        valid = (
            (truth > 0)
            & (pred_individual > 0)
            & (pred_joint > 0)
            & np.isfinite(truth)
            & np.isfinite(pred_individual)
            & np.isfinite(pred_joint)
        )

        truth = truth[valid]
        pred_individual = pred_individual[valid]
        pred_joint = pred_joint[valid]

        ax.scatter(
            truth,
            pred_individual,
            s=12,
            alpha=0.35,
            label="Individual"
        )

        ax.scatter(
            truth,
            pred_joint,
            s=12,
            alpha=0.35,
            label="Joint"
        )

        if len(truth):
            minimum = min(
                truth.min(),
                pred_individual.min(),
                pred_joint.min()
            )

            maximum = max(
                truth.max(),
                pred_individual.max(),
                pred_joint.max()
            )

            ax.plot(
                [minimum, maximum],
                [minimum, maximum],
                "k--",
                linewidth=1
            )

        ax.set_xscale("log")
        ax.set_yscale("log")

        ax.set_title(
            f"{target} — N={len(truth)}"
        )

        ax.set_xlabel("Observed")
        ax.set_ylabel("Predicted P50")

    axes[0].legend(loc="best")

    fig.tight_layout()

    fig.savefig(
        OUT / "Figures"
        / "Independent_Joint_vs_Individual_CompleteCase.png",
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)


# ================================================================
# FINAL CONSOLIDATED RESULTS
# ================================================================

stage_files = [
    OUT / "5Fold"
    / "Main_Pooled_Metrics.csv",

    OUT / "LORO"
    / "Main_Pooled_Metrics.csv",

    OUT / "Independent_Test"
    / "Main_Pooled_Metrics.csv"
]

available = [
    pd.read_csv(path)
    for path in stage_files
    if path.exists()
]

if available:

    all_metrics = pd.concat(
        available,
        ignore_index=True
    )

    all_metrics.to_csv(
        OUT / "All_Stages_All_Metrics.csv",
        index=False
    )

    main_columns = [
        "Stage",
        "Model",
        "Target",
        "N",
        "MdSA_pct",
        "R2",
        "RMSE",
        "MAE",
        "R2_log10",
        "RMSE_log10",
        "SSPB_pct",
        "PI90_Coverage_pct"
    ]

    main_table = all_metrics[
        main_columns
    ].copy()

    main_table.to_csv(
        OUT / "Main_Paper_Three_Stage_Metrics.csv",
        index=False
    )

    print("\n" + "=" * 80)
    print("FINAL MDN V6 SUMMARY")
    print("=" * 80)

    print(
        main_table.to_string(index=False)
    )

print("\nMDN V6 finished.")
print("All results saved to:", OUT)
print("Original datasets remain unchanged.")

# ================================================================
# MDN V6 — LONG-FORM DATA FOR FUTURE SCATTER/RESIDUAL PLOTS
# ================================================================
# The original per-fold, per-region, per-model prediction CSVs
# remain saved in their respective stage directories.
# The following combined export adds a convenient plotting table.
# It does NOT alter any measurements or prediction values.

plot_frames = []

for stage, prediction_groups in [
    ("5Fold", globals().get("cv_predictions", {}) if RUN_5FOLD else {}),
    ("LORO", globals().get("loro_predictions", {}) if RUN_LORO else {}),
    ("Independent_Test", globals().get("independent_predictions", {}) if RUN_INDEPENDENT else {})
]:
    for model_name, prediction_df in prediction_groups.items():
        for target in EXPERIMENTS[model_name]:
            columns = [
                "Source_Row_Index", "ID", "Dataset_ID", "Site_name",
                "Region_ID", "Region_Name", "Latitude", "Longitude",
                "Fold", "Held_Out_Region"
            ]
            columns = [c for c in columns if c in prediction_df.columns]
            part = prediction_df[columns].copy()
            part.insert(0, "Stage", stage)
            part.insert(1, "Model", model_name)
            part.insert(2, "Target", target)

            for value_key, new_name in [
                ("Observed", "Observed"),
                ("P50", "Predicted_P50"),
                ("P05", "Predicted_P05"),
                ("P95", "Predicted_P95"),
                ("RawNLL", "RawNLL"),
                ("P50_MemberMedian", "Predicted_MemberMedian")
            ]:
                part[new_name] = pd.to_numeric(
                    prediction_df[f"{target}_{value_key}"], errors="coerce"
                ).to_numpy()

            is_valid = (
                np.isfinite(part["Observed"])
                & np.isfinite(part["Predicted_P50"])
                & (part["Observed"] > 0)
                & (part["Predicted_P50"] > 0)
            )
            part["Residual_PredMinusObserved"] = np.where(
                is_valid, part["Predicted_P50"] - part["Observed"], np.nan
            )
            part["Absolute_Error"] = part["Residual_PredMinusObserved"].abs()
            part["Squared_Error"] = part["Residual_PredMinusObserved"] ** 2
            part["Absolute_Log10_Error"] = np.where(
                is_valid,
                np.abs(
                    np.log10(part["Predicted_P50"].where(is_valid))
                    - np.log10(part["Observed"].where(is_valid))
                ),
                np.nan
            )
            part["PI90_Width"] = (
                part["Predicted_P95"] - part["Predicted_P05"]
            )
            part["PI90_Contains_Observed"] = np.where(
                is_valid,
                (part["Observed"] >= part["Predicted_P05"])
                & (part["Observed"] <= part["Predicted_P95"]),
                np.nan
            )
            plot_frames.append(part)

if plot_frames:
    plot_all = pd.concat(plot_frames, ignore_index=True)
    plot_path = OUT / "Plotting_Data_All_Stages.csv"
    plot_all.to_csv(plot_path, index=False, float_format="%.12g")
    print("\nPlotting data saved:", plot_path)
    print("Rows (including unlabeled predictions):", len(plot_all))

print("\nOriginal training and test CSVs were not modified.")
