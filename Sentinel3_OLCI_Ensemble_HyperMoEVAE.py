# ============================================================================
# OLCI-MOE-VAE V2 | SENTINEL-3 OLCI | 10-SEED ENSEMBLES | NESTED CV + LORO + TEST
#
# Requires: numpy pandas scipy scikit-learn matplotlib
#                         torch optuna
# Two input CSVs remain unchanged.
# Architecture: 4 VAE experts, sparse noisy top-2 MoE gating, latent
# reparameterization, KL penalty, load balancing, task-specific scalar heads.
# This is a MODIFIED model inspired by Bai et al. 2026 and Li et al. 2026.
# ============================================================================

from pathlib import Path
import os, json, hashlib, random, warnings, gc, math, copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import optuna
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import r2_score
from scipy.stats import linregress
import matplotlib.pyplot as plt

# =========================== 1. SETTINGS ====================================
TRAIN_CSV = Path(os.environ.get('HMOE_TRAIN_CSV',
    'data/01_TRAIN_6810_OLCI_21Features_Final.csv'))
TEST_CSV = Path(os.environ.get('HMOE_TEST_CSV',
    'data/02_TEST_1700_OLCI_21Features_Final.csv'))
OUT_ROOT = Path(os.environ.get('HMOE_OUT',
    'results/sentinel3/HyperMoEVAE_V2'))
# Isolate corrected outputs from any old V2 checkpoints/predictions.
OUT = OUT_ROOT / 'V2_Corrected'
# Smoke tests never share the full-run cache.
if os.environ.get('HMOE_SMOKE', '0') == '1':
    OUT = OUT_ROOT / 'V2_Corrected_Smoke'

TARGETS = ['Chla', 'TSS', 'aCDOM440']
EXPERIMENTS = {
    'Individual_Chla': ['Chla'],
    'Individual_TSS': ['TSS'],
    'Individual_aCDOM440': ['aCDOM440'],
    'Joint_PartialLabels': ['Chla', 'TSS', 'aCDOM440']
}
SEEDS = [42, 123, 2025, 7, 77, 314, 999, 17, 101, 2026]
BASE_SEED = 42
N_FOLDS = 5
N_EXPERTS, TOP_K = 4, 2

# Nested HPO within EVERY CV/LORO outer training subset.
FINAL_HPO_TRIALS = 20
OUTER_HPO_TRIALS = 6
INNER_SPLITS = 2  # first 2 validation folds from 3-fold StratifiedGroupKFold
MAX_EPOCHS = 260
PATIENCE = 32
MIN_EPOCHS = 25
MC_DRAWS_PER_MEMBER = 12
PRED_BATCH = 512
MIN_LABELS_TO_FIT = 30

RUN_5FOLD = True
RUN_LORO = True
RUN_INDEPENDENT = True
CALIBRATE_HOLDOUT_FROM_CV = True
# Run full with 10 seeds; for small code-path smoke tests only use env switch.
SMOKE = os.environ.get('HMOE_SMOKE', '0') == '1'
if SMOKE:
    SEEDS = SEEDS[:2]
    FINAL_HPO_TRIALS = 1
    OUTER_HPO_TRIALS = 1
    MAX_EPOCHS = 5
    PATIENCE = 2
    MIN_EPOCHS = 2
    MC_DRAWS_PER_MEMBER = 3
    MIN_LABELS_TO_FIT = 7

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(min(6, max(1, (os.cpu_count() or 2) // 2)))
try:
    torch.use_deterministic_algorithms(True, warn_only=True)
except TypeError:
    pass
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
optuna.logging.set_verbosity(optuna.logging.WARNING)
for sub in ('QC','HPO','5Fold','LORO','Independent_Test','Comparisons','Diagnostics','Figures'):
    (OUT / sub).mkdir(parents=True, exist_ok=True)


def seed_all(s):
    s = int(s)
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()




    # =========================== 2. DATA & LEAKAGE AUDIT =========================
train = pd.read_csv(TRAIN_CSV, low_memory=False).reset_index(drop=True)
test = pd.read_csv(TEST_CSV, low_memory=False).reset_index(drop=True)
if (len(train), len(test)) != (6810, 1700) and not SMOKE:
    raise ValueError(f'Expected 6810/1700 rows, got {len(train)}/{len(test)}')
BANDS = [
    'OLCI_Rrs_412.500', 'OLCI_Rrs_442.500', 'OLCI_Rrs_490.000',
    'OLCI_Rrs_510.000', 'OLCI_Rrs_560.000', 'OLCI_Rrs_620.000',
    'OLCI_Rrs_665.000', 'OLCI_Rrs_673.750', 'OLCI_Rrs_681.250'
]
ENGINEERED_FEATURES = [
    'BR_560_665', 'BR_490_560', 'BR_443_490', 'BR_620_560',
    'BR_412_443', 'MBR_OC4', 'LH_560', 'LH_620', 'LH_674',
    'CI', 'NFHI_1', 'NFHI_2'
]
FEATURES = BANDS + ENGINEERED_FEATURES
for label, df in [('train', train), ('test', test)]:
    if 'ID' in df and df.ID.astype(str).str.strip().eq('GID_7323').any():
        raise ValueError(f'{label}: GID_7323 is still present; use the revised CSV.')
    missing = [c for c in FEATURES if c not in df]
    if missing:
        raise ValueError(f'{label}: missing OLCI features {missing}')
    if [c for c in df if c in FEATURES] != FEATURES:
        raise ValueError(f'{label}: OLCI feature order differs from expected order')
REQ = ['ID','Dataset_ID','Site_name','Latitude','Longitude','Region_ID'] + TARGETS
for label, df in [('train', train), ('test', test)]:
    absent = [c for c in REQ if c not in df]
    if absent: raise ValueError(f'{label} lacks columns: {absent}')
    if df.ID.isna().any() or df.ID.astype(str).duplicated().any():
        raise ValueError(f'{label}: missing/duplicate sample ID')
    if df.Region_ID.isna().any(): raise ValueError(f'{label}: Region_ID missing')
    for c in FEATURES + TARGETS + ['Latitude','Longitude']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    if not np.isfinite(df[FEATURES].to_numpy(np.float64)).all():
        raise ValueError(f'{label}: nonfinite OLCI input feature; fix QC upstream')
    # Only the original Rrs bands must be nonnegative.
    X = df[BANDS].to_numpy(np.float64)
    if not np.isfinite(X).all() or (X < 0).any():
        raise ValueError(f'{label}: negative or nonfinite Rrs; fix QC upstream')
    if (np.ptp(X, axis=1) < 1e-12).any():
        warnings.warn(f'{label} includes constant spectra; verify QC')
if set(train.ID.astype(str)).intersection(set(test.ID.astype(str))):
    raise ValueError('Leakage: duplicate sample ID across train and test')
train_hash = pd.util.hash_pandas_object(train[BANDS].round(12), index=False).to_numpy()
test_hash = pd.util.hash_pandas_object(test[BANDS].round(12), index=False).to_numpy()
if np.intersect1d(train_hash, test_hash).size:
    raise ValueError('Leakage: exact/rounded spectra overlap train and test')


def site_keys(df):
    bad = {'', 'nan','none','unknown','na','n/a','0'}
    s = set()
    for a,b in zip(df.Dataset_ID.fillna('').astype(str).str.strip().str.casefold(),
                   df.Site_name.fillna('').astype(str).str.strip().str.casefold()):
        if a not in bad and b not in bad: s.add((a,b))
    return s

shared = site_keys(train) & site_keys(test)
pd.DataFrame(sorted(shared), columns=['Dataset_ID','Site_name']).to_csv(
    OUT/'QC'/'Train_Test_Shared_Sites.csv', index=False)
if shared:
    warnings.warn(f'{len(shared)} site identifiers occur in BOTH train and test. '
                  'The independent test is not completely site-independent.')


def extract_y(df):
    y = df[TARGETS].to_numpy(np.float64)
    mask = np.isfinite(y) & (y > 0)
    for j, t in enumerate(TARGETS):
        if f'Has_{t}' in df:
            f = pd.to_numeric(df[f'Has_{t}'], errors='coerce').fillna(0).to_numpy()
            if ((f == 1) & ~mask[:,j]).any():
                raise ValueError(f'Invalid positive-flagged {t} label')
            mask[:,j] &= f == 1
    y = np.where(mask, y, 1.0)
    return y.astype(np.float32), mask

YTR, MTR = extract_y(train)
YTE, MTE = extract_y(test)

# Shape input follows the paper. Two OPTIONAL brightness terms mitigate the
# information loss caused by per-spectrum MinMax normalization (important TSS).
def spectral_shape_and_brightness(df):
    x = df[BANDS].to_numpy(np.float64)
    z = 10.0 * np.log(x + 1e-5)
    vmin = z.min(axis=1, keepdims=True)
    span = np.maximum(np.ptp(z, axis=1, keepdims=True), 1e-8)
    shape = (1.0 + 9.0 * (z-vmin) / span).astype(np.float32)
    b = np.column_stack([
        np.log10(x.mean(axis=1) + 1e-6),
        np.log10(x.max(axis=1) + 1e-6)
    ]).astype(np.float32)
    return shape, b

S_TR, B_TR = spectral_shape_and_brightness(train)
S_TE, B_TE = spectral_shape_and_brightness(test)
# S_* contains normalized raw-band shape followed by unscaled engineered features.
# These 12 engineered columns are scaled separately inside each training partition.
S_TR = np.column_stack([S_TR, train[ENGINEERED_FEATURES].to_numpy(np.float64)])
S_TE = np.column_stack([S_TE, test[ENGINEERED_FEATURES].to_numpy(np.float64)])


def make_groups(df, hashes):
    n = len(df); parent = np.arange(n); seen = {}
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[b]=a
    bad={'', 'nan','none','unknown','na','n/a','0'}
    for i in range(n):
        row = df.iloc[i]
        src = str(row.Dataset_ID).strip().casefold()
        sit = str(row.Site_name).strip().casefold()
        keys=[('rrs', int(hashes[i]))]
        if src not in bad and sit not in bad: keys.append(('site',src,sit))
        lat, lon = float(row.Latitude), float(row.Longitude)
        if np.isfinite(lat) and np.isfinite(lon) and abs(lat)<=90 and abs(lon)<=180 and (lat!=0 or lon!=0):
            keys.append(('coords',round(lat,4),round(lon,4)))
        for key in keys:
            if key in seen: union(i,seen[key])
            else: seen[key]=i
    return np.array([find(i) for i in range(n)],dtype=np.int64)

GROUPS = make_groups(train, train_hash)
REG = train.Region_ID.astype(str).to_numpy()
REGIONS = sorted(np.unique(REG).tolist())
if not set(test.Region_ID.astype(str).unique()).issubset(REGIONS):
    raise ValueError('Test contains region absent from train')
pd.DataFrame({'ID':train.ID, 'Region_ID':REG, 'Site_Group':GROUPS}).to_csv(
    OUT/'QC'/'Site_Groups.csv', index=False)

# Protect any cached experiments from inadvertent different run settings.
IDENTITY = dict(version='OLCI_MoEVAE_V2_Corrected_21Features_6810',
    train_sha256=sha256(TRAIN_CSV), test_sha256=sha256(TEST_CSV),
    bands=BANDS, features=FEATURES, engineered_scaling="training_median_IQR_no_clip",
    seeds=SEEDS, final_trials=FINAL_HPO_TRIALS,
    outer_trials=OUTER_HPO_TRIALS, inner_splits=INNER_SPLITS,
    max_epochs=MAX_EPOCHS, patience=PATIENCE, mc_draws=MC_DRAWS_PER_MEMBER,
    experts=N_EXPERTS, top_k=TOP_K)
identity_path=OUT/'QC'/'Run_Identity.json'
if identity_path.exists() and json.loads(identity_path.read_text()) != IDENTITY:
    raise RuntimeError('Run settings or input file changed in existing output folder. '
                       'Change OUT before rerunning to avoid mixed results.')
identity_path.write_text(json.dumps(IDENTITY, indent=2))

sample_counts=[]
for split, df, m in [('Train',train,MTR), ('Test',test,MTE)]:
    for j,t in enumerate(TARGETS):
        sample_counts.append(dict(Split=split,Target=t,N=len(df),Available=int(m[:,j].sum())))
pd.DataFrame(sample_counts).to_csv(OUT/'QC'/'Sample_Counts.csv',index=False)
print('Data QC passed | Device:', DEVICE, '| Dev:',len(train),'| Holdout:',len(test),
      '| Bands:',len(BANDS),'| Engineered:',len(ENGINEERED_FEATURES),
      '| Base inputs:',len(FEATURES),'| Optional brightness: 2',
      '| Regions:',REGIONS,'| Seeds:',len(SEEDS))
print(pd.DataFrame(sample_counts).to_string(index=False))








# =========================== 3. EXPERT NETWORK & GATING =====================
class VAEExpert(nn.Module):
    def __init__(self, din, dout, width, latent, dropout):
        super().__init__()
        a, b, c = width, max(32,width//2), max(16,width//4)
        self.encoder=nn.Sequential(
            nn.Linear(din,a),nn.LayerNorm(a),nn.LeakyReLU(.2),nn.Dropout(dropout),
            nn.Linear(a,b),nn.LeakyReLU(.2),nn.Linear(b,c),nn.LeakyReLU(.2))
        self.mu=nn.Linear(c,latent)
        self.logvar=nn.Linear(c,latent)
        self.decoder=nn.Sequential(
            nn.Linear(latent,c),nn.LeakyReLU(.2),
            nn.Linear(c,b),nn.LeakyReLU(.2),
            nn.Linear(b,a),nn.LeakyReLU(.2),nn.Linear(a,dout))

    def forward(self, x, stochastic):
        h=self.encoder(x); mu=self.mu(h); lv=self.logvar(h).clamp(-10.,6.)
        z=mu+torch.exp(.5*lv)*torch.randn_like(mu) if stochastic else mu
        p=self.decoder(z)
        kl=-.5*(1+lv-mu.square()-lv.exp()).sum(dim=1)
        return p,kl


class HyperMoEVAE(nn.Module):
    def __init__(self, din, dout, hp):
        super().__init__(); self.hp=hp
        self.experts=nn.ModuleList([
            VAEExpert(din,dout,hp['width'],hp['latent'],hp['dropout'])
            for _ in range(N_EXPERTS)])
        self.gate=nn.Linear(din,N_EXPERTS)
        self.noise=nn.Linear(din,N_EXPERTS)
        nn.init.normal_(self.gate.weight,std=.01)
        nn.init.zeros_(self.gate.bias)
        nn.init.zeros_(self.noise.weight)
        nn.init.constant_(self.noise.bias,-3.)

    def forward(self,x,stochastic=None):
        if stochastic is None: stochastic=self.training
        logits=self.gate(x)
        if self.training:
            sigma=F.softplus(self.noise(x))*self.hp['gate_noise']
            logits=logits+torch.randn_like(logits)*sigma
        best, ids=torch.topk(logits,k=TOP_K,dim=1)
        w=torch.zeros_like(logits).scatter(1,ids,F.softmax(best,dim=1))
        preds=[]; kls=[]
        for expert in self.experts:
            p,kl=expert(x,stochastic)
            preds.append(p);kls.append(kl)
        p=torch.stack(preds,dim=1)
        kl=torch.stack(kls,dim=1)
        out=(p*w.unsqueeze(-1)).sum(dim=1)
        kl_weighted=(kl*w).sum(dim=1).mean()/self.hp['latent']
        importance=w.mean(dim=0)
        balance=N_EXPERTS*(importance-1.0/N_EXPERTS).square().sum()
        return out,kl_weighted,balance,w


def masked_loss(pred, truth, mask, kind):
    m=mask.to(dtype=pred.dtype)
    if kind=='huber': diff=F.smooth_l1_loss(pred,truth,reduction='none',beta=.6)
    else: diff=(pred-truth).abs()
    task=(diff*m).sum(dim=0)/m.sum(dim=0).clamp_min(1)
    good=(m.sum(dim=0)>0).float()
    return (task*good).sum()/good.sum().clamp_min(1)








# =========================== 4. PER-PARTITION NORMALIZERS ====================
def fit_preprocess(idx, selected, hp):
    idx=np.asarray(idx,dtype=int)
    mu=[]; sd=[]
    for t in selected:
        j=TARGETS.index(t); y=YTR[idx,j][MTR[idx,j]]
        if len(y)<MIN_LABELS_TO_FIT: raise ValueError(f'Too few {t} labels in training split: {len(y)}')
        z=np.log10(y.astype(np.float64))
        mu.append(float(z.mean()));sd.append(float(max(z.std(),1e-5)))
    bn= B_TR[idx].astype(np.float64)
    # Fit engineered-feature statistics only on the current fit partition.
    eng = S_TR[idx, len(BANDS):].astype(np.float64)
    q25, q75 = np.percentile(eng, [25, 75], axis=0)
    eng_scale = q75 - q25
    eng_scale = np.where(eng_scale < 10 * np.finfo(np.float64).eps, 1.0, eng_scale)
    return dict(targets=list(selected), log_mean=mu, log_std=sd,
                brightness_mean=bn.mean(axis=0).tolist(),
                brightness_sd=np.maximum(bn.std(axis=0),1e-5).tolist(),
                engineered_center=np.median(eng, axis=0).tolist(),
                engineered_scale=eng_scale.tolist(),
                feature_names=list(FEATURES),
                use_brightness=bool(hp['brightness']))


def prep_x(shape, brightness, norm):
    # Preserve original normalized Rrs shape; scale indices independently.
    # No log transform or clipping on engineered features.
    if shape.ndim != 2 or shape.shape[1] != len(FEATURES):
        raise ValueError('Expected 21 base input features')
    eng = (shape[:, len(BANDS):] - np.asarray(norm['engineered_center'])) / np.asarray(norm['engineered_scale'])
    shape = np.column_stack([shape[:, :len(BANDS)], eng]).astype(np.float32)
    if not np.isfinite(shape).all():
        raise ValueError('Nonfinite preprocessed OLCI features')
    if not norm['use_brightness']: return shape.copy()
    b=(brightness-np.asarray(norm['brightness_mean']))/np.asarray(norm['brightness_sd'])
    b=np.clip(b,-8,8).astype(np.float32)
    return np.column_stack([shape,b]).astype(np.float32)


def prep_y(y,mask,selected,norm):
    js=[TARGETS.index(t) for t in selected]
    m=mask[:,js]
    out=np.zeros((len(y),len(js)),dtype=np.float32)
    for k,j in enumerate(js):
        out[m[:,k],k]=(np.log10(y[m[:,k],j])-norm['log_mean'][k])/norm['log_std'][k]
    return out,m


def train_model(idx, selected, hp, epochs, seed, val_idx=None):
    seed_all(seed)
    idx=np.asarray(idx,dtype=int)
    norm=fit_preprocess(idx,selected,hp)
    x=prep_x(S_TR[idx],B_TR[idx],norm)
    y, mask=prep_y(YTR[idx],MTR[idx],selected,norm)
    active=mask.any(axis=1)
    dataset=TensorDataset(torch.from_numpy(x[active]),torch.from_numpy(y[active]),
                          torch.from_numpy(mask[active]))
    loader=DataLoader(dataset,batch_size=hp['batch_size'],shuffle=True,num_workers=0)
    model=HyperMoEVAE(x.shape[1],len(selected),hp).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=hp['lr'],weight_decay=hp['weight_decay'])
    if val_idx is not None:
        xx=prep_x(S_TR[val_idx],B_TR[val_idx],norm)
        yy,mm=prep_y(YTR[val_idx],MTR[val_idx],selected,norm)
        used=mm.any(axis=1)
        if used.sum()<10: raise ValueError('Validation has insufficient labeled rows')
        xv=torch.from_numpy(xx[used]).to(DEVICE)
        yv=torch.from_numpy(yy[used]).to(DEVICE)
        mv=torch.from_numpy(mm[used]).to(DEVICE)
    best=float('inf'); best_epoch=0; wait=0; best_state=None
    history=[]
    for epoch in range(1,epochs+1):
        model.train()
        totals={'loss':0.0,'data_loss':0.0,'KL':0.0,'balance':0.0,'batches':0}
        for xb,yb,mb in loader:
            xb=xb.to(DEVICE);yb=yb.to(DEVICE);mb=mb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            p,kl,bal,_=model(xb,stochastic=True)
            data_loss=masked_loss(p,yb,mb,hp['loss'])
            # Gradual KL warmup to reduce latent posterior collapse.
            beta=hp['kl_weight']*min(1.0,epoch/max(1,int(.25*epochs)))
            total=data_loss+beta*kl+hp['balance_weight']*bal
            if not torch.isfinite(total): raise FloatingPointError('NaN/Inf model loss')
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(),3.0)
            opt.step()
            totals['loss']+=float(total.item())
            totals['data_loss']+=float(data_loss.item())
            totals['KL']+=float(kl.item())
            totals['balance']+=float(bal.item())
            totals['batches']+=1
        n_batches=max(1,totals['batches'])
        row=dict(Epoch=epoch,Training_Total_Loss=totals['loss']/n_batches,
                 Training_Masked_Data_Loss=totals['data_loss']/n_batches,
                 Training_KL=totals['KL']/n_batches,
                 Training_Balance=totals['balance']/n_batches,
                 Validation_Abs_Error_Standardized_Log=np.nan)
        if val_idx is None:
            history.append(row)
            continue
        model.eval()
        with torch.no_grad():
            err=0.0;num=0
            for k in range(0,len(xv),PRED_BATCH):
                pred,_,_,_=model(xv[k:k+PRED_BATCH],stochastic=False)
                # Validation: same normalized-log MAE for all candidate loss types.
                m=mv[k:k+PRED_BATCH].float()
                err+=((pred-yv[k:k+PRED_BATCH]).abs()*m).sum().item()
                num+=int(m.sum().item())
            score=err/max(num,1)
        row['Validation_Abs_Error_Standardized_Log']=score
        history.append(row)
        if score<best-1e-4:
            best=score;best_epoch=epoch;wait=0
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:wait+=1
        if epoch>=MIN_EPOCHS and wait>=PATIENCE: break
    if val_idx is not None:
        if best_state is None:raise RuntimeError('No finite best validation model')
        model.load_state_dict(best_state)
    model.training_history=history
    return model,norm,best,best_epoch if val_idx is not None else epochs






# =========================== 5. NESTED HYPERPARAMETER OPTIMIZATION ============
def inner_pairs(idx,seed):
    idx=np.asarray(idx,dtype=int)
    cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=seed)
    res=[]
    for a,b in cv.split(np.zeros(len(idx)),REG[idx],GROUPS[idx]):
        aa,bb=idx[a],idx[b]
        if set(GROUPS[aa]) & set(GROUPS[bb]): raise RuntimeError('Inner leakage')
        res.append((aa,bb))
        if len(res)==INNER_SPLITS:break
    return res


def hp_space(trial):
    return dict(width=trial.suggest_categorical('width',[96,128,192,256]),
        latent=trial.suggest_categorical('latent',[8,16,32]),
        dropout=trial.suggest_categorical('dropout',[0.,.05,.1,.2]),
        brightness=trial.suggest_categorical('brightness',[False,True]),
        loss=trial.suggest_categorical('loss',['mae','huber']),
        batch_size=trial.suggest_categorical('batch_size',[128,256]),
        lr=trial.suggest_float('lr',8e-5,2e-3,log=True),
        weight_decay=trial.suggest_float('weight_decay',1e-7,1e-3,log=True),
        kl_weight=trial.suggest_float('kl_weight',1e-5,1e-2,log=True),
        balance_weight=trial.suggest_float('balance_weight',1e-4,.1,log=True),
        gate_noise=trial.suggest_categorical('gate_noise',[.5,1.,1.5]))


def tune(idx, selected, folder, trials, seed):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    pairs=inner_pairs(idx,seed)
    db='sqlite:///'+(folder/'hpo.sqlite3').resolve().as_posix()
    study=optuna.create_study(study_name='TPE',direction='minimize',
        sampler=optuna.samplers.TPESampler(seed=seed),storage=db,load_if_exists=True)
    def objective(trial):
        hp=hp_space(trial);scores=[];epochs=[]
        for k,(a,b) in enumerate(pairs):
            m=None
            try:
                m,norm,score,ep=train_model(a,selected,hp,MAX_EPOCHS,
                    seed+trial.number*1009+k*71,val_idx=b)
                if not np.isfinite(score):return float('inf')
                scores.append(score);epochs.append(ep)
            except (ValueError,RuntimeError,FloatingPointError) as exc:
                trial.set_user_attr('failure',repr(exc)[:200]);return float('inf')
            finally:
                del m;gc.collect()
                if DEVICE.type=='cuda':torch.cuda.empty_cache()
        epoch_choice=int(np.clip(np.median(epochs),MIN_EPOCHS,MAX_EPOCHS))
        trial.set_user_attr('epochs',epoch_choice)
        return float(np.mean(scores))
    # Existing COMPLETE trials count even if their score is infinite; prevent
    # unlimited reruns on persistent numerical failure.
    done=sum(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials)
    if done<trials:study.optimize(objective,n_trials=trials-done,gc_after_trial=True)
    successes=[t for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE
               and t.value is not None and np.isfinite(t.value)]
    if not successes:raise RuntimeError(f'All HPO trials failed: {folder}')
    best=min(successes,key=lambda t:t.value)
    config=dict(hyperparameters=best.params,epochs=best.user_attrs['epochs'],
                best_inner_log_MAE=best.value,successful_trials=len(successes),
                requested_trials=trials)
    (folder/'Best.json').write_text(json.dumps(config,indent=2))
    pd.DataFrame([dict(trial=t.number,score=t.value,epochs=t.user_attrs.get('epochs'),
                       **t.params) for t in successes]).to_csv(folder/'Trials.csv',index=False)
    return best.params,int(best.user_attrs['epochs'])





# =========================== 6. METRICS ======================================
def metrics_of(df,target,stage,model,subset, interval='raw'):
    obs=df[target+'_Observed'].to_numpy(float)
    p=df[target+'_P50'].to_numpy(float)
    lo=df[target+('_P05_CAL' if interval=='calibrated' else '_P05_RAW')].to_numpy(float)
    hi=df[target+('_P95_CAL' if interval=='calibrated' else '_P95_RAW')].to_numpy(float)
    eligible=np.isfinite(obs)&(obs>0)
    good=eligible&np.isfinite(p)&(p>0)&np.isfinite(lo)&(lo>0)&np.isfinite(hi)&(hi>0)
    d=dict(Stage=stage,Model=model,Target=target,Subset=str(subset),
           Interval_Type=interval,N=int(good.sum()),N_Eligible=int(eligible.sum()),
           Invalid_Predictions=int((eligible&~good).sum()))
    keys=['R2','RMSE','MAE','R2_log10','RMSE_log10','MAE_log10','MdSA_pct','SSPB_pct',
          'MAPE_pct','Bias_raw','Bias_log10','Slope_raw','Slope_log10',
          'RMSLE_log10','RMSLD','PI90_Coverage_pct','PI90_MeanWidth','Mean_RawNLL']
    if good.sum()==0:return {**d,**{k:np.nan for k in keys}}
    y=obs[good];z=p[good];a=np.log10(y);b=np.log10(z)
    lr=np.log(z/y);mid=float(np.median(lr))
    def slope(x,v):
        return float(linregress(x,v).slope) if len(x)>2 and np.std(x)>0 else np.nan
    d.update(R2=float(r2_score(y,z)) if len(y)>1 else np.nan,
        RMSE=float(np.sqrt(np.mean((y-z)**2))), MAE=float(np.mean(np.abs(y-z))),
        R2_log10=float(r2_score(a,b)) if len(y)>1 else np.nan,
        RMSE_log10=float(np.sqrt(np.mean((a-b)**2))), MAE_log10=float(np.mean(np.abs(a-b))),
        MdSA_pct=float(100*np.expm1(np.median(np.abs(lr)))),
        SSPB_pct=float(100*np.sign(mid)*np.expm1(abs(mid))),
        MAPE_pct=float(100*np.mean(np.abs(z-y)/y)),
        Bias_raw=float(np.mean(z-y)),Bias_log10=float(np.mean(b-a)),
        Slope_raw=slope(y,z),Slope_log10=slope(a,b),
        RMSLE_log10=float(np.sqrt(np.mean((a-b)**2))),
        RMSLD=float(np.sqrt(np.mean((np.log1p(y)-np.log1p(z))**2))),
        PI90_Coverage_pct=float(100*np.mean((y>=lo[good])&(y<=hi[good]))),
        PI90_MeanWidth=float(np.mean(hi[good]-lo[good])),Mean_RawNLL=np.nan)
    return d



# =========================== 7. EVALUATE 10 MODEL MEMBERS ====================
@torch.no_grad()
def one_member_predict(model,norm,shape,bright,seed):
    seed_all(seed)
    model.eval(); x=prep_x(shape,bright,norm)
    zs=[]; samples=[];weights=[]
    mu=np.asarray(norm['log_mean']);sd=np.asarray(norm['log_std'])
    for i in range(0,len(x),PRED_BATCH):
        xb=torch.from_numpy(x[i:i+PRED_BATCH]).to(DEVICE)
        point,_,_,gates=model(xb,stochastic=False)
        zs.append((point.cpu().numpy()*sd+mu).astype(np.float32))
        weights.append(gates.cpu().numpy())
        draw=[]
        for _ in range(MC_DRAWS_PER_MEMBER):
            p,_,_,_=model(xb,stochastic=True)
            draw.append((p.cpu().numpy()*sd+mu).astype(np.float32))
        samples.append(np.stack(draw,axis=0))
    point=np.concatenate(zs,axis=0)
    draw=np.concatenate(samples,axis=1)
    w=np.concatenate(weights,axis=0)
    return point,draw,w


def pred_frame(df,indices,selected,preds):
    ix=np.asarray(indices,dtype=int)
    cols=[c for c in ['ID','Dataset_ID','Site_name','Latitude','Longitude','Region_ID','Region_Name'] if c in df]
    frame=df.iloc[ix][cols].reset_index(drop=True).copy()
    frame.insert(0,'Source_Row_Index',ix)
    mask=MTR if df is train else MTE
    truth=YTR if df is train else YTE
    for j,t in enumerate(selected):
        tid=TARGETS.index(t)
        frame[t+'_Observed']=np.where(mask[ix,tid],truth[ix,tid],np.nan)
        for field,array in preds[t].items():frame[t+'_'+field]=array
    return frame


def fit_ensemble(stage,name,selected,fit_idx,eval_idx,folder,seed_offset,
                 source='train',preset=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    pred_path=folder/'Ensemble_Predictions.csv'
    if (pred_path.exists() and
        len(list(folder.glob('Member_*.pt')))==len(SEEDS) and
        all((folder/f).exists() for f in ('Per_Seed_Predictions.csv','Per_Seed_Metrics.csv','Expert_Usage.csv'))):
        cache = pd.read_csv(pred_path,low_memory=False)
        if (len(cache)==len(eval_idx) and
            np.array_equal(cache.Source_Row_Index.to_numpy(dtype=int), np.asarray(eval_idx,dtype=int))):
            return cache
    if preset is None:
        hp,epochs=tune(fit_idx,selected,folder/'Inner_HPO',OUTER_HPO_TRIALS,
                       BASE_SEED+seed_offset)
    else:hp,epochs=preset
    (folder/'Selected_Config.json').write_text(json.dumps(dict(hyperparameters=hp,epochs=epochs),indent=2))
    xshape=S_TR[eval_idx] if source=='train' else S_TE[eval_idx]
    xbright=B_TR[eval_idx] if source=='train' else B_TE[eval_idx]
    member_points=[];member_draws=[]; member_rows=[]; gate_rows=[]; seed_pred_rows=[]
    for number,s in enumerate(SEEDS,1):
        saved=folder/f'Member_{number:02d}_seed_{s}.pt'
        real_seed=int(s)  # same identifiable base seed in every CV/LORO partition
        if saved.is_file():
            ck=torch.load(saved,map_location='cpu',weights_only=False)
            if ck['hp']!=hp or ck['epochs']!=epochs or ck['seed']!=real_seed:
                raise RuntimeError(f'Cached member inconsistent: {saved}')
            norm=ck['norm']
            if ck.get('features') != FEATURES or ck.get('bands') != BANDS or ck.get('targets') != selected:
                raise RuntimeError(f'Cached member feature/target mismatch: {saved}')
            model=HyperMoEVAE(len(FEATURES)+(2 if hp['brightness'] else 0),len(selected),hp)
            model.load_state_dict(ck['weights'])
            model.to(DEVICE)
        else:
            model,norm,_,_=train_model(fit_idx,selected,hp,epochs,real_seed)
            pd.DataFrame(model.training_history).to_csv(
                folder/f'Member_{number:02d}_Training_History.csv', index=False)
            torch.save(dict(weights={k:v.detach().cpu() for k,v in model.state_dict().items()},
                            hp=hp,epochs=epochs,seed=real_seed,norm=norm,
                            bands=BANDS,features=FEATURES,targets=selected),saved)
        point,draw,gates=one_member_predict(model,norm,xshape,xbright,real_seed+seed_offset*10000+817)
        member_points.append(point)
        member_draws.append(draw)
        usage=gates.mean(axis=0)
        gate_rows.append(dict(Stage=stage,Model=name,Member=number,Seed=real_seed,
                              **{f'Expert_{k+1}_MeanWeight':float(w) for k,w in enumerate(usage)},
                              Gate_Entropy=float(np.mean(-np.sum(gates*np.log(gates+1e-10),axis=1)))))
        point_raw=np.power(10,np.clip(np.quantile(draw,.50,axis=0),-12,12))
        for j,t in enumerate(selected):
            truth=YTR if source=='train' else YTE
            mm=MTR if source=='train' else MTE
            tid=TARGETS.index(t)
            obs=np.where(mm[eval_idx,tid],truth[eval_idx,tid],np.nan)
            member_lo=np.power(10,np.clip(np.quantile(draw[:,:,j],.05,axis=0),-12,12))
            member_hi=np.power(10,np.clip(np.quantile(draw[:,:,j],.95,axis=0),-12,12))
            d=pd.DataFrame({t+'_Observed':obs,t+'_P50':point_raw[:,j],
                            t+'_P05_RAW':member_lo,t+'_P95_RAW':member_hi})
            seed_pred_rows.append(pd.DataFrame({
                'Stage':stage,'Model':name,'Target':t,'Member':number,
                'Seed':real_seed,'Source_Row_Index':eval_idx,
                'Region_ID': (train if source=='train' else test).Region_ID.iloc[eval_idx].to_numpy(),
                'Observed':obs,'P50':point_raw[:,j],
                'P05_RAW':member_lo,'P95_RAW':member_hi
            }))
            met=metrics_of(d,t,stage,name,'Member_'+str(number))
            met.update(Seed=real_seed,Member=number)
            member_rows.append(met)
        print(f'    {stage:<16} {name:<23} member {number:02d}/{len(SEEDS)} seed={real_seed}')
        del model;gc.collect()
        if DEVICE.type=='cuda':torch.cuda.empty_cache()
    member_points=np.stack(member_points,axis=0) # [members, obs, targets]
    all_draws=np.concatenate(member_draws,axis=0) # [members*mc, obs, targets]
    point_log=np.quantile(all_draws,.50,axis=0) # true sampled ensemble median (log10)
    # These intervals represent empirical member + latent variability, not a
    # calibrated posterior. Calibrated intervals are separately labeled.
    lo=np.quantile(all_draws,.05,axis=0)
    hi=np.quantile(all_draws,.95,axis=0)
    preds={}
    for j,t in enumerate(selected):
        preds[t]={
            'P50':np.power(10,np.clip(point_log[:,j],-12,12)),
            'P05_RAW':np.power(10,np.clip(lo[:,j],-12,12)),
            'P95_RAW':np.power(10,np.clip(hi[:,j],-12,12)),
            'Log10_P50':point_log[:,j],
            'SeedSD_log10':member_points[:,:,j].std(axis=0,ddof=1) if len(SEEDS)>1 else np.zeros(len(eval_idx)), # deterministic latent-mean estimates
            'TotalDrawSD_log10':all_draws[:,:,j].std(axis=0)
        }
    out_df=pred_frame(train if source=='train' else test,eval_idx,selected,preds)
    if stage=='5Fold':out_df['Fold']=folder.name
    if stage=='LORO':out_df['Held_Out_Region']=folder.name
    pd.DataFrame(member_rows).to_csv(folder/'Per_Seed_Metrics.csv',index=False)
    pd.concat(seed_pred_rows,ignore_index=True).to_csv(
        folder/'Per_Seed_Predictions.csv',index=False)
    pd.DataFrame(gate_rows).to_csv(folder/'Expert_Usage.csv',index=False)
    out_df.to_csv(pred_path,index=False,float_format='%.12g')
    return out_df

    
    # =========================== 8. STAGE RESULT TABLES =========================
def summarize(stage,frames,has_folds=False):
    folder=OUT/stage
    pooled=[];regional=[];foldrows=[]
    for name,df in frames.items():
        for t in EXPERIMENTS[name]:
            pooled.append(metrics_of(df,t,stage,name,'ALL'))
            for region,g in df.groupby('Region_ID'):
                regional.append(metrics_of(g,t,stage,name,region))
            if has_folds:
                for fold,g in df.groupby('Fold'):
                    foldrows.append(metrics_of(g,t,stage,name,fold))
    pd.DataFrame(pooled).to_csv(folder/'Main_Pooled_Metrics.csv',index=False)
    pd.DataFrame(regional).to_csv(folder/'Regional_Metrics.csv',index=False)
    if has_folds:
        fd=pd.DataFrame(foldrows)
        fd.to_csv(folder/'Fold_Metrics.csv',index=False)
        cols=['R2','R2_log10','RMSE','MAE','MAE_log10','MdSA_pct','SSPB_pct','PI90_Coverage_pct']
        fd.groupby(['Model','Target'])[cols].agg(['mean','std']).to_csv(folder/'Fold_Mean_SD.csv')
    return pd.DataFrame(pooled)


def joint_comparison(frames,stage):
    joint=frames['Joint_PartialLabels']
    common=set(joint.loc[joint[[t+'_Observed' for t in TARGETS]].notna().all(axis=1),
                         'Source_Row_Index'])
    rows=[]
    for t in TARGETS:
        a=frames['Individual_'+t];b=joint
        fields=['Source_Row_Index',t+'_Observed',t+'_P50',t+'_P05_RAW',t+'_P95_RAW']
        mm=a[fields].merge(b[fields],on='Source_Row_Index',suffixes=('_I','_J'),validate='one_to_one')
        for condition in ['TargetAvailable','ThreeTargetsObserved']:
            sub=mm if condition=='TargetAvailable' else mm[mm.Source_Row_Index.isin(common)]
            for model,suffix in [('Individual_'+t,'I'),('Joint_PartialLabels','J')]:
                z=pd.DataFrame({c:sub[c+'_'+suffix].to_numpy() for c in fields[1:]})
                rows.append(metrics_of(z,t,stage,model,condition))
    pd.DataFrame(rows).to_csv(OUT/'Comparisons'/f'{stage}_Individual_vs_Joint.csv',index=False)


def diagnostic_and_figures(frames,stage):
    errors=[]
    fig,axes=plt.subplots(2,3,figsize=(16,9),constrained_layout=True)
    for col,t in enumerate(TARGETS):
        for row,name in enumerate(['Individual_'+t,'Joint_PartialLabels']):
            df=frames[name]
            o=df[t+'_Observed'].to_numpy(float);p=df[t+'_P50'].to_numpy(float)
            good=np.isfinite(o)&(o>0)&np.isfinite(p)&(p>0)
            ax=axes[row,col]
            ax.scatter(o[good],p[good],s=14,alpha=.4,rasterized=True)
            if good.any():
                v=np.r_[o[good],p[good]];lo,hi=np.min(v),np.max(v)
                if hi>lo:ax.plot([lo,hi],[lo,hi],ls='--',lw=1,color='black')
            ax.set_xscale('log');ax.set_yscale('log')
            ax.set_xlabel('Observed');ax.set_ylabel('Predicted')
            ax.set_title(f'{t} | '+('Individual' if row==0 else 'Joint')+f' | N={good.sum()}')
            if good.any():
                cols=[c for c in ['ID','Region_ID','Source_Row_Index','Fold','Held_Out_Region'] if c in df]
                d=df.loc[good,cols].copy()
                d['Model']=name;d['Target']=t
                d['Observed']=o[good];d['Predicted']=p[good]
                d['Squared_Error']=(p[good]-o[good])**2
                errors.append(d.nlargest(50,'Squared_Error'))
    fig.savefig(OUT/'Figures'/f'{stage}_Scatter.png',dpi=240)
    plt.close(fig)
    if errors:pd.concat(errors,ignore_index=True).to_csv(
        OUT/'Diagnostics'/f'{stage}_Top50_Errors.csv',index=False)


def collect_seed_metrics(stage):
    folder=OUT/stage
    paths=sorted(folder.glob('**/Per_Seed_Predictions.csv'))
    if not paths:return
    per_partition=sorted(folder.glob('**/Per_Seed_Metrics.csv'))
    if per_partition:
        pd.concat((pd.read_csv(p) for p in per_partition),ignore_index=True).to_csv(
            folder/'All_Partition_Seed_Metrics.csv',index=False)
    all_preds=pd.concat((pd.read_csv(p) for p in paths),ignore_index=True)
    # Save a consolidated observation-level file so every seed can be audited.
    all_preds.to_csv(folder/'All_Seed_Level_Predictions.csv',index=False)
    metric_rows=[]
    for (name,t,number,seed),g in all_preds.groupby(['Model','Target','Member','Seed']):
        x=g[['Observed','P50','P05_RAW','P95_RAW']].copy()
        x.columns=[t+'_Observed',t+'_P50',t+'_P05_RAW',t+'_P95_RAW']
        m=metrics_of(x,t,stage,name,'POOLED_SEED')
        m['Member']=int(number);m['Seed']=int(seed)
        if int(seed) != int(SEEDS[int(number)-1]):
            raise RuntimeError('Inconsistent seed across partitions; cannot pool')
        expected = len(train) if stage in ('5Fold','LORO') else len(test)
        if len(g) != expected or g.Source_Row_Index.duplicated().any():
            raise RuntimeError(f'Incomplete or repeated per-seed coverage: {stage} {name} {t} member {number}')
        metric_rows.append(m)
    seed_metrics=pd.DataFrame(metric_rows)
    seed_metrics.to_csv(folder/'Pooled_Per_Seed_Metrics.csv',index=False)
    columns=['R2','R2_log10','RMSE','MAE','MAE_log10','MdSA_pct',
             'SSPB_pct','PI90_Coverage_pct']
    seed_metrics.groupby(['Model','Target'])[columns].agg(['mean','std']).to_csv(
        folder/'Pooled_Seed_Mean_SD.csv')

# =========================== 9. FINAL HPO ===================================
BEST={}
for k,(name,selected) in enumerate(EXPERIMENTS.items()):
    print(f'\n[FINAL HPO] {name} | trials={FINAL_HPO_TRIALS} | max epochs={MAX_EPOCHS}')
    hp,epochs=tune(np.arange(len(train)),selected,OUT/'HPO'/name,
                   FINAL_HPO_TRIALS,BASE_SEED+5000+k*300)
    BEST[name]=(hp,epochs)
    print('  Selected epochs:',epochs,'| HP:',hp)
(OUT/'HPO'/'Final_Configurations.json').write_text(json.dumps(
    {k:dict(hyperparameters=v[0],epochs=v[1]) for k,v in BEST.items()},indent=2))



# =========================== 10. GROUPED 5-FOLD =============================
CV_FRAMES={}
if RUN_5FOLD:
    cv=StratifiedGroupKFold(n_splits=N_FOLDS,shuffle=True,random_state=BASE_SEED)
    pairs=[];assignment=np.full(len(train),-1)
    for fold,(a,b) in enumerate(cv.split(S_TR,REG,GROUPS),1):
        if set(GROUPS[a]) & set(GROUPS[b]):raise RuntimeError('Outer site leakage')
        assignment[b]=fold;pairs.append((fold,a,b))
    if (assignment<0).any():raise RuntimeError('Some training rows missing outer fold')
    pd.DataFrame(dict(ID=train.ID,Region_ID=REG,Site_Group=GROUPS,Fold=assignment)).to_csv(
        OUT/'5Fold'/'Fold_Assignments.csv',index=False)
    for n,(name,selected) in enumerate(EXPERIMENTS.items()):
        parts=[]
        for fold,a,b in pairs:
            print(f'\n[5FOLD] {name}, fold {fold}/5; train={len(a)} val={len(b)}')
            df=fit_ensemble('5Fold',name,selected,a,b,OUT/'5Fold'/name/f'Fold_{fold}',
                            seed_offset=1000+n*100+fold)
            parts.append(df)
        d=pd.concat(parts,ignore_index=True).sort_values('Source_Row_Index')
        if len(d)!=len(train) or d.Source_Row_Index.duplicated().any():
            raise RuntimeError('Invalid five-fold OOF sample coverage')
        d.to_csv(OUT/'5Fold'/name/'Pooled_OOF_Ensemble.csv',index=False)
        CV_FRAMES[name]=d
    summarize('5Fold',CV_FRAMES,has_folds=True)
    joint_comparison(CV_FRAMES,'5Fold')
    diagnostic_and_figures(CV_FRAMES,'5Fold')
    collect_seed_metrics('5Fold')






# =========================== 11. GEOGRAPHIC LORO ============================
LORO_FRAMES={}
if RUN_LORO:
    for n,(name,selected) in enumerate(EXPERIMENTS.items()):
        parts=[]
        for j,region in enumerate(REGIONS,1):
            a=np.flatnonzero(REG!=region);b=np.flatnonzero(REG==region)
            if set(GROUPS[a]) & set(GROUPS[b]):
                raise RuntimeError(f'Grouping conflicts with Region_ID for region={region}')
            print(f'\n[LORO] {name}, exclude region={region}; train={len(a)} eval={len(b)}')
            df=fit_ensemble('LORO',name,selected,a,b,OUT/'LORO'/name/str(region),
                            seed_offset=2000+n*100+j)
            parts.append(df)
        d=pd.concat(parts,ignore_index=True).sort_values('Source_Row_Index')
        if len(d)!=len(train) or d.Source_Row_Index.duplicated().any():
            raise RuntimeError('Invalid LORO coverage')
        d.to_csv(OUT/'LORO'/name/'Pooled_LORO_Ensemble.csv',index=False)
        LORO_FRAMES[name]=d
    summarize('LORO',LORO_FRAMES)
    joint_comparison(LORO_FRAMES,'LORO')
    diagnostic_and_figures(LORO_FRAMES,'LORO')
    collect_seed_metrics('LORO')
    


    # =========================== 12. OOF-BASED INTERVAL CALIBRATION ==============
def oof_calibrators(frames):
    records=[];cal={}
    for name,df in frames.items():
        cal[name]={}
        for t in EXPERIMENTS[name]:
            obs=df[t+'_Observed'].to_numpy(float)
            low=df[t+'_P05_RAW'].to_numpy(float)
            high=df[t+'_P95_RAW'].to_numpy(float)
            good=np.isfinite(obs)&(obs>0)&np.isfinite(low)&(low>0)&np.isfinite(high)&(high>0)
            if good.sum()<30:raise ValueError(f'Insufficient OOF calibration labels: {name} {t}')
            residual=np.maximum.reduce([
                np.log10(low[good])-np.log10(obs[good]),
                np.log10(obs[good])-np.log10(high[good]),
                np.zeros(good.sum())])
            n=len(residual)
            level=min(1.,np.ceil((n+1)*.9)/n)
            q=float(np.quantile(residual,level,method='higher'))
            cal[name][t]=q
            records.append(dict(Model=name,Target=t,N=n,Expansion_log10=q,
                                Multiplicative_Expansion=10**q))
    pd.DataFrame(records).to_csv(OUT/'Independent_Test'/'OOF_Interval_Calibration.csv',index=False)
    return cal






# =========================== 13. INDEPENDENT HOLDOUT ========================
TEST_FRAMES={}
if RUN_INDEPENDENT:
    if CALIBRATE_HOLDOUT_FROM_CV and not CV_FRAMES:
        raise RuntimeError('Must run 5-fold CV for OOF interval calibration')
    cal=oof_calibrators(CV_FRAMES) if CALIBRATE_HOLDOUT_FROM_CV else None
    for n,(name,selected) in enumerate(EXPERIMENTS.items()):
        print(f'\n[HOLDOUT] {name} 10-member ensemble, hyperparameters from development data')
        df=fit_ensemble('Independent_Test',name,selected,
            np.arange(len(train)),np.arange(len(test)),OUT/'Independent_Test'/name,
            seed_offset=3000+n*100,source='test',preset=BEST[name])
        if cal is not None:
            for t in selected:
                q=cal[name][t]
                df[t+'_P05_CAL']=np.power(10,np.clip(np.log10(df[t+'_P05_RAW'])-q,-12,12))
                df[t+'_P95_CAL']=np.power(10,np.clip(np.log10(df[t+'_P95_RAW'])+q,-12,12))
        df.to_csv(OUT/'Independent_Test'/name/'Holdout_With_Intervals.csv',index=False)
        TEST_FRAMES[name]=df
    summarize('Independent_Test',TEST_FRAMES)
    if cal is not None:
        cal_m=[]
        for name,df in TEST_FRAMES.items():
            for t in EXPERIMENTS[name]:
                cal_m.append(metrics_of(df,t,'Independent_Test',name,'ALL','calibrated'))
        pd.DataFrame(cal_m).to_csv(OUT/'Independent_Test'/'Calibrated_Interval_Metrics.csv',index=False)
    joint_comparison(TEST_FRAMES,'Independent_Test')
    diagnostic_and_figures(TEST_FRAMES,'Independent_Test')
    collect_seed_metrics('Independent_Test')
    


# =========================== 14. COMBINED METRICS & PLOT TABLE ===============
stage_tables=[];all_long=[]
for stage,frames in [('5Fold',CV_FRAMES),('LORO',LORO_FRAMES),('Independent_Test',TEST_FRAMES)]:
    if not frames:continue
    stage_tables.append(pd.read_csv(OUT/stage/'Main_Pooled_Metrics.csv'))
    for name,df in frames.items():
        for t in EXPERIMENTS[name]:
            cols=[c for c in ['ID','Region_ID','Region_Name','Latitude','Longitude',
                             'Source_Row_Index','Fold','Held_Out_Region'] if c in df]
            q=df[cols].copy()
            q.insert(0,'Stage',stage);q.insert(1,'Model',name);q.insert(2,'Target',t)
            for key in ['Observed','P50','P05_RAW','P95_RAW','Log10_P50','SeedSD_log10','TotalDrawSD_log10']:
                q[key]=df[t+'_'+key].to_numpy()
            if stage=='Independent_Test' and cal is not None:
                q['P05_CAL']=df[t+'_P05_CAL'];q['P95_CAL']=df[t+'_P95_CAL']
            q['Residual']=q.P50-q.Observed
            q['Absolute_Error']=q.Residual.abs()
            q['Squared_Error']=q.Residual**2
            all_long.append(q)
if stage_tables:
    met=pd.concat(stage_tables,ignore_index=True)
    met.to_csv(OUT/'All_Stages_All_Metrics.csv',index=False)
    fields=['Stage','Model','Target','N','R2','R2_log10','RMSE','MAE',
            'MdSA_pct','SSPB_pct','PI90_Coverage_pct','PI90_MeanWidth']
    met[fields].to_csv(OUT/'Main_Paper_Metrics.csv',index=False)
    print('\nFINAL ENSEMBLE METRICS (uncalibrated 90% intervals):\n')
    print(met[fields].to_string(index=False))
if all_long:
    pd.concat(all_long,ignore_index=True).to_csv(OUT/'All_Plotting_Data.csv',index=False)
print('\nCOMPLETE. All outputs in:',OUT)
print('CAVEAT: raw latent+ensemble intervals are NOT calibrated prediction densities.')
print('CAVEAT: calibrated holdout intervals are an empirical OOF adjustment.')
print('CAVEAT: Mean_RawNLL is unavailable; this MoE-VAE is not an MDN.')
print('V2-CORRECTED: P50 is the empirical median across member latent draws. Per-seed results pool by fixed seed.')
