# ============================================================================
# HYBRID MOE-VAE + FULL-COVARIANCE MDN | SENTINEL-3 OLCI | 5 SEEDS
# Version: 1.0 | Research prototype; NOT a claim of superior performance.
# One-cell Jupyter script. Read-only input. All outputs in a NEW directory.
# Architecture: 4 variational spectral experts; noisy sparse top-2 gating;
#   gated latent fusion + spectral skip; Gaussian-mixture density head.
#   Auxiliary reconstruction of the preprocessed input makes the VAE designation explicit.
#   KL warmup uses the SAME FIXED duration in tuning and final fitting.
#   Missing-label joint retrieval via observed-dimension marginal NLL.
# Experiments: 3 individual + 1 partial-label joint.
# Evaluation: nested site-group 5-fold, nested 6-region LORO, holdout;
#   each outer fit reserves an internal site-grouped calibration subset.
# Uncertainty: integrated latent/member MDN predictive distribution,
#   raw and split-style post-calibrated 90% intervals, interval scores.
# IMPORTANT: Spatial / grouped calibration lacks unconditional finite-sample
# conformal guarantees under shift; report empirical regional coverage.
# ============================================================================

import os, json, hashlib, random, warnings, math, gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import r2_score
from scipy.special import ndtr, logsumexp
from scipy.stats import norm
import optuna

# ---------------------------- USER SETTINGS ---------------------------------
TRAIN_CSV = Path(os.environ.get('OLCI_TRAIN_CSV', 'data/01_TRAIN_6810_OLCI_21Features_Final.csv'))
TEST_CSV  = Path(os.environ.get('OLCI_TEST_CSV', 'data/02_TEST_1700_OLCI_21Features_Final.csv'))
OUT = Path(os.environ.get('OLCI_HYBRID_OUTPUT_DIR', 'results/sentinel3/Hybrid'))
TARGETS = ['Chla', 'TSS', 'aCDOM440']
EXPERIMENTS = {
    'Individual_Chla': ['Chla'],
    'Individual_TSS': ['TSS'],
    'Individual_aCDOM440': ['aCDOM440'],
    'Joint_PartialLabels': TARGETS,
}
SEEDS = [42, 123, 2025, 7, 77]  # Match original PACE hybrid ensemble.
N_FOLDS = 5
CALIBRATION_FRACTION_APPROX = 0.15  # Grouped ~1/6; exact size varies by sites.
CALIBRATION_SPLITS = 6
MAX_EPOCHS = 180
PATIENCE = 24
MIN_EPOCHS = 18
KL_WARMUP_EPOCHS = 35  # IMPORTANT: fixed across all training runs
FINAL_HPO_TRIALS = 16
OUTER_HPO_TRIALS = 6
INNER_CV_PAIRS = 2
MC_DRAWS = 3  # Inference integrates MDN densities over latent draws & members
VAL_MC_DRAWS = 2  # Validation integrates latent draws, like deployment inference
BATCH_SIZE_PRED = 256
MIN_TARGET_LABELS = 25
RUN_FIVEFOLD, RUN_LORO, RUN_INDEPENDENT = True, True, True
VERSION = 'OLCI_MoEVAE_MDN_fullcov_recon_splitcal_V1.2_21F_5seed'
SMOKE = os.environ.get('HYBRID_MDN_SMOKE', '0') == '1'
if SMOKE:
    SEEDS = [42]
    N_FOLDS = 3
    CALIBRATION_SPLITS = 4
    MAX_EPOCHS, MIN_EPOCHS, PATIENCE = 4, 2, 2
    KL_WARMUP_EPOCHS = 3
    FINAL_HPO_TRIALS, OUTER_HPO_TRIALS, INNER_CV_PAIRS = 1, 1, 1
    MC_DRAWS, VAL_MC_DRAWS, MIN_TARGET_LABELS = 1, 1, 5
    TRAIN_CSV = Path(os.environ['HYBRID_TRAIN_CSV'])
    TEST_CSV = Path(os.environ['HYBRID_TEST_CSV'])
    OUT = Path(os.environ['HYBRID_OUT'])

# Refuse unidentified nonempty output folders rather than mixing cached runs.
if OUT.exists() and any(OUT.iterdir()) and not (OUT/'QC'/'Manifest.json').is_file():
    raise RuntimeError(f'Nonempty output without run manifest: {OUT}. Use a fresh folder.')
OUT.mkdir(parents=True, exist_ok=True)
for section in ['QC', 'HPO', '5Fold', 'LORO', 'Independent_Test', 'Comparisons', 'Diagnostics']:
    (OUT / section).mkdir(exist_ok=True)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(min(6, max(1, (os.cpu_count() or 2)//2)))
optuna.logging.set_verbosity(optuna.logging.WARNING)


def seed_everything(s):
    s = int(s)
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def digest_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def digest_indices(idx):
    return hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()


# ----------------------------- DATA & GROUPS --------------------------------
train = pd.read_csv(TRAIN_CSV, low_memory=False).reset_index(drop=True)
test = pd.read_csv(TEST_CSV, low_memory=False).reset_index(drop=True)
if not SMOKE and (len(train), len(test)) != (6810, 1700):
    raise ValueError(f'Expected 6810/1700 rows; obtained {len(train)}/{len(test)}')
BANDS = [
    'OLCI_Rrs_412.500', 'OLCI_Rrs_442.500', 'OLCI_Rrs_490.000',
    'OLCI_Rrs_510.000', 'OLCI_Rrs_560.000', 'OLCI_Rrs_620.000',
    'OLCI_Rrs_665.000', 'OLCI_Rrs_673.750', 'OLCI_Rrs_681.250'
]
ENGINEERED = [
    'BR_560_665', 'BR_490_560', 'BR_443_490', 'BR_620_560', 'BR_412_443',
    'MBR_OC4', 'LH_560', 'LH_620', 'LH_674', 'CI', 'NFHI_1', 'NFHI_2'
]
FEATURES = BANDS + ENGINEERED
for name, df in [('train', train), ('test', test)]:
    if [c for c in df.columns if c in FEATURES] != FEATURES:
        raise ValueError(f'{name}: missing or incorrectly ordered 21 OLCI features')
    if 'ID' in df and df.ID.astype(str).str.strip().eq('GID_7323').any():
        raise ValueError(f'{name}: GID_7323 is present; verify revised CSV')
for name, df in [('train', train), ('test', test)]:
    need = ['ID','Dataset_ID','Site_name','Latitude','Longitude','Region_ID'] + TARGETS
    missing = set(need) - set(df.columns)
    if missing: raise ValueError(f'{name} missing required columns: {sorted(missing)}')
    if df.ID.isna().any() or df.ID.astype(str).duplicated().any():
        raise ValueError(f'{name}: missing/duplicate IDs')
    if df.Region_ID.isna().any(): raise ValueError(f'{name}: missing region')
    for c in FEATURES + TARGETS + ['Latitude','Longitude']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    rr = df[BANDS].to_numpy(np.float64)
    if not np.isfinite(rr).all() or (rr < 0).any():
        raise ValueError(f'{name}: negative or nonfinite reflectances; fix input QC upstream')
    if not np.isfinite(df[FEATURES].to_numpy(np.float32)).all():
        raise ValueError(f'{name}: nonfinite model features; fix QC upstream')
    # Signed line heights and CI are valid; do not remove or clamp them here.

XTR = train[FEATURES].to_numpy(np.float32)
XTE = test[FEATURES].to_numpy(np.float32)


def labels(df):
    y = df[TARGETS].to_numpy(np.float64)
    mask = np.isfinite(y) & (y > 0)
    for j,t in enumerate(TARGETS):
        if f'Has_{t}' in df.columns:
            flag = pd.to_numeric(df[f'Has_{t}'],errors='coerce').fillna(0).to_numpy()
            if ((flag == 1) & ~mask[:,j]).any():
                raise ValueError(f'Invalid observed label for {t}')
            mask[:,j] &= flag == 1
    return np.where(mask, y, 1.0).astype(np.float32), mask

YTR, MTR = labels(train)
YTE, MTE = labels(test)
REG = train.Region_ID.astype(str).to_numpy()
REGIONS = sorted(np.unique(REG))
if not set(test.Region_ID.astype(str)).issubset(set(REGIONS)):
    raise ValueError('Test has a region not in development data')
if set(train.ID.astype(str)) & set(test.ID.astype(str)):
    raise ValueError('Identical IDs across train/test')
H_TR = pd.util.hash_pandas_object(train[BANDS].round(12), index=False).to_numpy()
H_TE = pd.util.hash_pandas_object(test[BANDS].round(12), index=False).to_numpy()
if np.intersect1d(H_TR, H_TE).size:
    raise ValueError('Identical spectra found across train/test')


def site_groups(df, spectra_hash):
    n = len(df); parent = np.arange(n); first = {}
    bad = {'', 'nan', 'none', 'unknown', 'na', 'n/a', '0'}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    def unite(i,j):
        a,b = root(i),root(j)
        if a != b: parent[b] = a
    for i, r in enumerate(df.itertuples(index=False)):
        # Attribute lookup works because source columns have simple names.
        src,site = str(getattr(r,'Dataset_ID')).strip().lower(), str(getattr(r,'Site_name')).strip().lower()
        keys = [('spec',int(spectra_hash[i]))]
        if src not in bad and site not in bad: keys.append(('site',src,site))
        lat,lon = float(getattr(r,'Latitude')),float(getattr(r,'Longitude'))
        if np.isfinite(lat) and np.isfinite(lon) and abs(lat)<=90 and abs(lon)<=180 and (lat!=0 or lon!=0):
            keys.append(('coord',round(lat,4),round(lon,4)))
        for key in keys:
            if key in first: unite(i,first[key])
            else: first[key] = i
    return np.asarray([root(i) for i in range(n)])

identity = dict(version=VERSION, train_sha=digest_file(TRAIN_CSV), test_sha=digest_file(TEST_CSV),
                bands=BANDS, features=FEATURES, seeds=SEEDS, folds=N_FOLDS, calibration_splits=CALIBRATION_SPLITS,
                max_epochs=MAX_EPOCHS, patience=PATIENCE, warmup=KL_WARMUP_EPOCHS,
                final_trials=FINAL_HPO_TRIALS, outer_trials=OUTER_HPO_TRIALS,
                inner_pairs=INNER_CV_PAIRS, mc_draws=MC_DRAWS,
                val_mc_draws=VAL_MC_DRAWS,targets=TARGETS, experiments=EXPERIMENTS,
                min_epochs=MIN_EPOCHS, min_target_labels=MIN_TARGET_LABELS,
                pred_batch=BATCH_SIZE_PRED, smoke=SMOKE)
manifest = OUT/'QC'/'Manifest.json'
if manifest.exists() and json.loads(manifest.read_text()) != identity:
    raise RuntimeError('Output directory has different settings/data. Use a fresh OUT folder')
manifest.write_text(json.dumps(identity,indent=2))


GROUPS = site_groups(train, H_TR)
train_sites = set(zip(train.Dataset_ID.astype(str).str.casefold(),train.Site_name.astype(str).str.casefold()))
test_sites = set(zip(test.Dataset_ID.astype(str).str.casefold(),test.Site_name.astype(str).str.casefold()))
shared_sites = train_sites & test_sites
if shared_sites: warnings.warn(f'{len(shared_sites)} source/site names occur in train AND test; test is not fully site-independent')
pd.DataFrame(sorted(shared_sites),columns=['Dataset','Site']).to_csv(OUT/'QC'/'Shared_Sites.csv',index=False)
pd.DataFrame({'ID':train.ID,'Region_ID':REG,'Site_Group':GROUPS}).to_csv(OUT/'QC'/'Site_Groups.csv',index=False)
if not SMOKE and len(REGIONS)!=6: raise ValueError('Expected six LORO regions')
print('Loaded:',len(train),'development,',len(test),'test; regions:',REGIONS,'device:',DEVICE)
print('Development target labels:',dict(zip(TARGETS,MTR.sum(axis=0))))
print('Test target labels:',dict(zip(TARGETS,MTE.sum(axis=0))))



# ------------------------- TRAIN-ONLY PREPROCESS ----------------------------
def spectral_shape_and_brightness(x):
    x = x[:, :len(BANDS)]  # Only physical reflectance bands.
    a = np.log10(x.astype(np.float64) + 1e-5)
    lo = a.min(axis=1,keepdims=True)
    span = np.maximum(a.max(axis=1,keepdims=True)-lo,1e-9)
    shape = (2*(a-lo)/span - 1).astype(np.float32)
    bright = np.stack([np.log10(x.mean(axis=1)+1e-6),np.log10(x.max(axis=1)+1e-6)],axis=1)
    return shape,bright.astype(np.float32)


def fit_preprocess(fit_idx, selected, input_mode):
    fit_idx = np.asarray(fit_idx,dtype=int)
    # Preserve the two paper-inspired vs MDN-style representations for HPO ablation.
    if input_mode == 'robust_raw':
        sc = RobustScaler().fit(XTR[fit_idx])
        x_center,x_scale = sc.center_.tolist(),sc.scale_.tolist()
        bmean,bsd = None,None
    else:
        _,b = spectral_shape_and_brightness(XTR[fit_idx])
        bmean = b.mean(axis=0).tolist()
        bsd = np.maximum(b.std(axis=0),1e-5).tolist()
        sc = RobustScaler().fit(XTR[fit_idx, len(BANDS):])
        x_center,x_scale = sc.center_.tolist(),sc.scale_.tolist()
    means,sds = [],[]
    for t in selected:
        j = TARGETS.index(t)
        vals = np.log10(YTR[fit_idx,j][MTR[fit_idx,j]].astype(np.float64))
        if len(vals)<MIN_TARGET_LABELS: raise ValueError(f'Insufficient {t} train labels')
        means.append(float(vals.mean()));sds.append(float(max(vals.std(),1e-5)))
    return dict(input_mode=input_mode,x_center=x_center,x_scale=x_scale,
                bmean=bmean,bsd=bsd,log_mean=means,log_std=sds,targets=list(selected))


def transform_x(x, pp):
    if pp['input_mode']=='robust_raw':
        z = (x.astype(np.float64)-np.asarray(pp['x_center']))/np.asarray(pp['x_scale'])
    else:
        shape, b = spectral_shape_and_brightness(x)
        engineered = (x[:, len(BANDS):].astype(np.float64)-np.asarray(pp['x_center']))/np.asarray(pp['x_scale'])
        z = np.column_stack([shape,engineered,(b-np.asarray(pp['bmean']))/np.asarray(pp['bsd'])])
    return np.clip(z,-10,10).astype(np.float32)


def transform_y(y,m,pp):
    indices=[TARGETS.index(t) for t in pp['targets']]
    mm=m[:,indices].copy()
    z=np.zeros((len(y),len(indices)),np.float32)
    for k,j in enumerate(indices):
        good=mm[:,k]
        z[good,k]=(np.log10(y[good,j])-pp['log_mean'][k])/pp['log_std'][k]
    return z,mm


# ---------------------------- MODEL ARCHITECTURE ----------------------------
class VariationalSpectralExpert(nn.Module):
    def __init__(self,d_in,width,latent,dropout):
        super().__init__()
        mid=max(32,width//2)
        self.encoder=nn.Sequential(nn.Linear(d_in,width),nn.LayerNorm(width),nn.SiLU(),
                                   nn.Dropout(dropout),nn.Linear(width,mid),nn.SiLU())
        self.mu=nn.Linear(mid,latent)
        self.logvar=nn.Linear(mid,latent)
        # Explicit decoder reconstructs the preprocessed input spectrum.
        self.reconstructor=nn.Sequential(nn.Linear(latent,mid),nn.SiLU(),nn.Linear(mid,d_in))
    def forward(self,x,sample=True):
        h=self.encoder(x)
        mu=self.mu(h)
        logvar=self.logvar(h).clamp(-9,5)
        z=mu+torch.exp(0.5*logvar)*torch.randn_like(mu) if sample else mu
        reconstruction=self.reconstructor(z)
        kl=-0.5*(1+logvar-mu.square()-logvar.exp()).sum(dim=-1)
        return z,reconstruction,kl


class VariationalMoEMDN(nn.Module):
    def __init__(self,input_dim,d,hp):
        super().__init__()
        self.d=int(d);self.k=int(hp['mixtures']);self.latent=int(hp['latent'])
        self.experts=nn.ModuleList([VariationalSpectralExpert(input_dim,int(hp['width']),
                                  self.latent,float(hp['dropout'])) for _ in range(4)])
        self.gate=nn.Linear(input_dim,4)
        self.noise=nn.Linear(input_dim,4)
        nn.init.zeros_(self.gate.bias)
        nn.init.constant_(self.noise.bias,-3)
        # Direct spectral skip helps preserve brightness and local spectral detail.
        self.skip=nn.Sequential(nn.Linear(input_dim,self.latent),nn.LayerNorm(self.latent),nn.SiLU())
        h=int(hp['head_width'])
        self.head=nn.Sequential(nn.Linear(self.latent*2,h),nn.SiLU(),nn.Dropout(float(hp['dropout'])))
        triangular=self.d*(self.d+1)//2
        self.weight_head=nn.Linear(h,self.k)
        self.mean_head=nn.Linear(h,self.k*self.d)
        self.chol_head=nn.Linear(h,self.k*triangular)
        li,lj=torch.tril_indices(self.d,self.d)
        self.register_buffer('li',li);self.register_buffer('lj',lj)

    def forward(self,x,sample=True):
        logits=self.gate(x)
        if self.training:
            amp=F.softplus(self.noise(x))*0.3
            logits=logits+amp*torch.randn_like(logits)
        top,ind=torch.topk(logits,k=2,dim=-1)
        gate=torch.zeros_like(logits).scatter(1,ind,F.softmax(top,dim=-1))
        zs,recons,kls=[],[],[]
        for expert in self.experts:
            z,rc,kl=expert(x,sample=sample)
            zs.append(z);recons.append(rc);kls.append(kl)
        zs=torch.stack(zs,dim=1)
        fused=(zs*gate.unsqueeze(-1)).sum(dim=1)
        reconstruction=(torch.stack(recons,dim=1)*gate.unsqueeze(-1)).sum(dim=1)
        kl=(torch.stack(kls,dim=1)*gate).sum(dim=1).mean()/self.latent
        usage=gate.mean(dim=0)
        balancing=4*(usage-0.25).square().sum()
        hidden=self.head(torch.cat([fused,self.skip(x)],dim=-1))
        logw=F.log_softmax(self.weight_head(hidden),dim=-1)
        means=5*torch.tanh(self.mean_head(hidden).reshape(-1,self.k,self.d)/5)
        rawchol=self.chol_head(hidden).reshape(-1,self.k,self.d*(self.d+1)//2)
        lower=means.new_zeros((len(x),self.k,self.d,self.d))
        lower[:,:,self.li,self.lj]=2*torch.tanh(rawchol/2)
        diag=torch.arange(self.d,device=x.device)
        lower[:,:,diag,diag]=F.softplus(lower[:,:,diag,diag]).clamp(0.045,2.0)+1e-3
        return logw,means,lower,kl,balancing,reconstruction,gate


def masked_joint_nll(logw,mu,lower,z,mask):
    # Correct marginal mixture likelihood over each row's observed dimensions.
    # A joint complete-case row contributes its *joint* likelihood, preserving covariance.
    cov=lower@lower.transpose(-1,-2)
    d=z.shape[1]
    bits=(mask.long()*(2**torch.arange(d,device=z.device))).sum(dim=1)
    total=z.new_zeros(());weight=0
    for pattern in range(1,2**d):
        rows=torch.where(bits==pattern)[0]
        if not rows.numel(): continue
        cols=[j for j in range(d) if pattern&(1<<j)]
        sub_cov=cov[rows][:,:,cols,:][:,:,:,cols]
        jitter=1e-5*torch.eye(len(cols),device=z.device,dtype=z.dtype)
        L=torch.linalg.cholesky(sub_cov+jitter)
        dist=torch.distributions.MultivariateNormal(mu[rows][:,:,cols],scale_tril=L)
        lp=dist.log_prob(z[rows][:,None,cols])
        # Average by target dimensions for balanced incomplete-label contribution.
        row_loss=-torch.logsumexp(logw[rows]+lp,dim=1)/len(cols)
        total=total+row_loss.sum();weight+=len(rows)
    if not weight: raise ValueError('No observed labels in minibatch')
    return total/weight


# ------------------------- TRAINING / EARLY STOP -----------------------------
def train_one(fit_idx,selected,hp,seed,max_epochs=MAX_EPOCHS,val_idx=None,fixed_epochs=None):
    seed_everything(seed)
    fit_idx=np.asarray(fit_idx,dtype=int)
    pp=fit_preprocess(fit_idx,selected,hp['input_mode'])
    x=transform_x(XTR[fit_idx],pp)
    y,m=transform_y(YTR[fit_idx],MTR[fit_idx],pp)
    good=m.any(axis=1)
    x,y,m=x[good],y[good],m[good]
    region=REG[fit_idx][good]
    if len(x)<MIN_TARGET_LABELS: raise ValueError('Too few train observations')
    counts=pd.Series(region).value_counts().to_dict()
    powers=np.array([counts[r]**(-float(hp['region_power'])) for r in region],float)
    powers=np.clip(powers/powers.mean(),0.2,4.)
    gen=torch.Generator().manual_seed(int(seed))
    sampler=WeightedRandomSampler(torch.tensor(powers,dtype=torch.double),
                                  num_samples=len(x),replacement=True,generator=gen)
    loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y),
                  torch.from_numpy(m)),batch_size=int(hp['batch_size']),sampler=sampler,num_workers=0)
    model=VariationalMoEMDN(x.shape[1],len(selected),hp).to(DEVICE)
    optimizer=torch.optim.AdamW(model.parameters(),lr=float(hp['lr']),weight_decay=float(hp['weight_decay']))
    vx=vy=vm=None
    if val_idx is not None:
        vx=transform_x(XTR[val_idx],pp)
        vy,vm=transform_y(YTR[val_idx],MTR[val_idx],pp)
        active=vm.any(axis=1)
        if active.sum()<8: raise ValueError('Too few validation labels')
        vx=torch.from_numpy(vx[active]).to(DEVICE)
        vy=torch.from_numpy(vy[active]).to(DEVICE)
        vm=torch.from_numpy(vm[active]).to(DEVICE)
    epochs=int(fixed_epochs if fixed_epochs is not None else max_epochs)
    best=float('inf');best_epoch=0;wait=0;best_weights=None;history=[]
    for epoch in range(1,epochs+1):
        model.train();running=[]; components=[]
        for xb,yb,mb in loader:
            xb,yb,mb=xb.to(DEVICE),yb.to(DEVICE),mb.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logw,mu,L,kl,balance,reconstruction,_=model(xb,sample=True)
            data_loss=masked_joint_nll(logw,mu,L,yb,mb)
            beta=float(hp['kl_weight'])*min(1.,epoch/max(1,KL_WARMUP_EPOCHS))
            recon_loss=F.smooth_l1_loss(reconstruction,xb,beta=1.0)
            loss=(data_loss+beta*kl+float(hp['balance_weight'])*balance
                  +float(hp['recon_weight'])*recon_loss)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.)
            optimizer.step();running.append(float(loss.detach()))
            components.append([float(v.detach()) for v in (data_loss,kl,balance,recon_loss)])
        score=np.nan
        if val_idx is not None:
            model.eval();s=0.;n=0
            with torch.no_grad():
                for start in range(0,len(vx),BATCH_SIZE_PRED):
                    batch=slice(start,start+BATCH_SIZE_PRED)
                    # Evaluate the same marginal predictive density used at
                    # inference, integrated over stochastic latent draws.
                    # Fixed RNG within a fork avoids validation-MC noise from
                    # driving early stopping and preserves training RNG state.
                    gpu_devices=[torch.cuda.current_device()] if DEVICE.type=='cuda' else []
                    with torch.random.fork_rng(devices=gpu_devices):
                        torch.manual_seed(125791 + start)
                        all_logw,all_mu,all_L=[],[],[]
                        for _ in range(VAL_MC_DRAWS):
                            logw,mu,L,*_=model(vx[batch],sample=True)
                            all_logw.append(logw-math.log(VAL_MC_DRAWS))
                            all_mu.append(mu);all_L.append(L)
                    loss=masked_joint_nll(torch.cat(all_logw,dim=1),
                        torch.cat(all_mu,dim=1),torch.cat(all_L,dim=1),vy[batch],vm[batch])
                    s+=float(loss)*len(vx[batch]);n+=len(vx[batch])
            score=s/max(n,1)
            if np.isfinite(score) and score<best-1e-4:
                best,best_epoch,wait=score,epoch,0
                best_weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:
                wait+=1
        avg_data,avg_kl,avg_balance,avg_recon=np.mean(components,axis=0)
        history.append(dict(Epoch=epoch,Train_Loss=float(np.mean(running)),Validation_NLL=score,
                            KL_Coefficient=beta,Train_Data_NLL=avg_data,Train_KL=avg_kl,
                            Train_Balance=avg_balance,Train_Reconstruction=avg_recon))
        if val_idx is not None and epoch>=MIN_EPOCHS and wait>=PATIENCE: break
    if val_idx is not None:
        if best_weights is None: raise FloatingPointError('No valid validation model')
        model.load_state_dict(best_weights)
    model.eval()
    return model,pp,float(best),int(best_epoch if val_idx is not None else epochs),history


# -------------------------- GROUPED SPLITTING -------------------------------
def inner_pairs(idx,seed,n_pairs):
    idx=np.asarray(idx,dtype=int)
    strata=REG[idx];groups=GROUPS[idx]
    n_groups=len(np.unique(groups))
    if n_groups<3: raise ValueError('Too few independent groups for nested tuning')
    cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=seed)
    pairs=[]
    for a,b in cv.split(np.zeros(len(idx)),strata,groups):
        if set(groups[a]) & set(groups[b]): raise RuntimeError('Inner site leakage')
        pairs.append((idx[a],idx[b]))
        if len(pairs)>=n_pairs:break
    return pairs


def proper_fit_cal_split(idx,seed):
    idx=np.asarray(idx,dtype=int)
    groups=GROUPS[idx]
    if len(np.unique(groups))<CALIBRATION_SPLITS: raise ValueError('Not enough sites to split calibration')
    folds=list(StratifiedGroupKFold(n_splits=CALIBRATION_SPLITS,shuffle=True,
                             random_state=int(seed)).split(np.zeros(len(idx)),REG[idx],groups))
    # Choose a training-only calibration fold with valid labels for every target.
    # Prefer coverage of the expected fraction and all geographic regions.
    desired=len(idx)/CALIBRATION_SPLITS
    options=[]
    for fit,cal in folds:
        counts=MTR[idx[cal]].sum(axis=0)
        valid=counts.min()>=MIN_TARGET_LABELS
        score=abs(len(cal)-desired)/max(desired,1)
        score+=sum(r not in set(REG[idx[cal]]) for r in set(REG[idx]))*.05
        options.append((not valid,score,fit,cal,counts))
    _,_,fit,cal,counts=min(options,key=lambda item:(item[0],item[1]))
    if counts.min()<MIN_TARGET_LABELS:
        raise ValueError(f'Insufficient calibration labels per target: {counts}')
    f,c=idx[fit],idx[cal]
    if set(GROUPS[f]) & set(GROUPS[c]):raise RuntimeError('Calibration site leakage')
    return f,c


def parameter_space(trial):
    return {
       'input_mode':trial.suggest_categorical('input_mode',['robust_raw','shape_brightness']),
       'width':trial.suggest_categorical('width',[64,96,128]),
       'latent':trial.suggest_categorical('latent',[16,32]),
       'head_width':trial.suggest_categorical('head_width',[64,96]),
       'mixtures':trial.suggest_categorical('mixtures',[2,3]),
       'dropout':trial.suggest_categorical('dropout',[0.10,0.20,0.30]),
       'batch_size':trial.suggest_categorical('batch_size',[128,256]),
       'lr':trial.suggest_float('lr',2e-4,1.5e-3,log=True),
       'weight_decay':trial.suggest_float('weight_decay',1e-6,1e-3,log=True),
       'kl_weight':trial.suggest_categorical('kl_weight',[0.0001,0.001]),
       'balance_weight':trial.suggest_categorical('balance_weight',[0.001,0.01]),
       'recon_weight':trial.suggest_categorical('recon_weight',[0.005,0.02]),
       'region_power':trial.suggest_categorical('region_power',[0.0,0.5]),
    }


def tune(fit_idx,selected,folder,trials,seed):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    config=folder/'Best.json'; h=digest_indices(fit_idx)
    if config.exists():
        old=json.loads(config.read_text())
        if old.get('train_hash')==h and old.get('trial_target')==trials:
            return old['hyperparameters'],int(old['epochs'])
        raise RuntimeError('Stale HPO cache; change OUT folder')
    pairs=inner_pairs(fit_idx,int(seed),INNER_CV_PAIRS)
    study=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=seed))
    def objective(trial):
        hp=parameter_space(trial);losses=[];epochs=[]
        for i,(a,b) in enumerate(pairs):
            try:
                model,pp,loss,ep,_=train_one(a,selected,hp,int(seed+1009*trial.number+31*i),val_idx=b)
                if not np.isfinite(loss):return float('inf')
                losses.append(loss);epochs.append(ep)
                del model
            except (ValueError,RuntimeError,FloatingPointError,torch.linalg.LinAlgError) as error:
                trial.set_user_attr('failure',repr(error)[:250]);return float('inf')
            finally:
                gc.collect()
                if DEVICE.type=='cuda':torch.cuda.empty_cache()
        trial.set_user_attr('selected_epochs',int(np.clip(np.median(epochs),MIN_EPOCHS,MAX_EPOCHS)))
        return float(np.mean(losses))
    study.optimize(objective,n_trials=int(trials),gc_after_trial=True)
    successful=[t for t in study.trials if t.value is not None and np.isfinite(t.value)]
    if not successful:raise RuntimeError(f'No successful tuning trials: {folder}')
    best=min(successful,key=lambda t:t.value)
    result=dict(train_hash=h,trial_target=trials,hyperparameters=best.params,
                epochs=best.user_attrs['selected_epochs'],inner_nll=best.value)
    config.write_text(json.dumps(result,indent=2))
    pd.DataFrame([dict(Trial=t.number,NLL=t.value,Epochs=t.user_attrs.get('selected_epochs'),
                  **t.params) for t in successful]).to_csv(folder/'Trials.csv',index=False)
    return result['hyperparameters'],int(result['epochs'])


# ------------------- PREDICT DISTRIBUTIONS + METRICS -------------------------
def mixture_quantile(mu,sd,w,q):
    # Shapes: [n_obs,n_components], all quantities in log10(target) domain.
    low=np.min(mu-9*sd,axis=1)
    high=np.max(mu+9*sd,axis=1)
    for _ in range(40):
        middle=(low+high)/2
        cdf=(w*ndtr((middle[:,None]-mu)/sd)).sum(axis=1)
        low=np.where(cdf<q,middle,low);high=np.where(cdf>=q,middle,high)
    return (low+high)/2


@torch.no_grad()
def predict_members(members,x,source,idx,selected,seed=777):
    seed_everything(seed)
    meta=source.iloc[idx].reset_index(drop=True)
    frame=meta[[c for c in ['ID','Dataset_ID','Site_name','Region_ID','Region_Name','Latitude','Longitude'] if c in meta]].copy()
    frame.insert(0,'Source_Row_Index',idx)
    observed,observed_mask = (YTR,MTR) if source is train else (YTE,MTE)
    for t in selected:
        j=TARGETS.index(t)
        frame[t+'_Observed']=np.where(observed_mask[idx,j],observed[idx,j],np.nan)
    gate_sum=np.zeros(4,np.float64);gate_count=0
    accum={t:{'P05':[],'P50':[],'P95':[],'Mean':[],'NLL_log10':[]} for t in selected}
    for first in range(0,len(idx),BATCH_SIZE_PRED):
        last=min(first+BATCH_SIZE_PRED,len(idx))
        chunk=x[idx[first:last]]
        weights,means,scales=[],[],[]
        for net,pp in members:
            xx=torch.from_numpy(transform_x(chunk,pp)).to(DEVICE)
            log_mean=np.asarray(pp['log_mean'],np.float64)
            log_std=np.asarray(pp['log_std'],np.float64)
            for draw in range(MC_DRAWS):
                net.eval()
                logw,m,chol,kl,bal,rec,gate=net(xx,sample=True)
                # Marginal standard deviations: diag(LL^T)^(1/2).
                w=np.exp(logw.cpu().numpy()).astype(np.float64)
                means.append(m.cpu().numpy()*log_std[None,None,:]+log_mean[None,None,:])
                scales.append((chol.square().sum(dim=-1).sqrt().cpu().numpy())*log_std[None,None,:])
                weights.append(w)
                gate_sum+=gate.sum(dim=0).cpu().numpy();gate_count+=len(xx)
        W=np.concatenate(weights,axis=1)
        W=W/W.sum(axis=1,keepdims=True)
        MU=np.concatenate(means,axis=1)
        SD=np.maximum(np.concatenate(scales,axis=1),1e-5)
        for j,t in enumerate(selected):
            mu=MU[:,:,j];sd=SD[:,:,j]
            # P05,P50,P95 are exact quantiles of the integrated MDN mixture,
            # up to binary-search numerical tolerance (not seed-spread quantiles).
            q05=mixture_quantile(mu,sd,W,.05)
            q50=mixture_quantile(mu,sd,W,.50)
            q95=mixture_quantile(mu,sd,W,.95)
            pred_mean=np.sum(W*np.exp(np.clip(mu*np.log(10)+0.5*(sd*np.log(10))**2,-30,30)),axis=1)
            yy=frame[t+'_Observed'].to_numpy(float)[first:last]
            nll=np.full(len(yy),np.nan)
            good=np.isfinite(yy)&(yy>0)
            if good.any():
                logpdf=norm.logpdf(np.log10(yy[good])[:,None],loc=mu[good],scale=sd[good])
                nll[good]=-logsumexp(np.log(np.maximum(W[good],1e-300))+logpdf,axis=1)
            for key,a in [('P05',10**np.clip(q05,-12,12)),('P50',10**np.clip(q50,-12,12)),
                          ('P95',10**np.clip(q95,-12,12)),('Mean',pred_mean),('NLL_log10',nll)]:
                accum[t][key].append(a)
    for t in selected:
        for key,arr in accum[t].items():frame[f'{t}_{key}']=np.concatenate(arr)
    return frame,dict(enumerate((gate_sum/max(gate_count,1)).tolist(),1))


def conformal_q(cal_df,t):
    y=cal_df[f'{t}_Observed'].to_numpy(float)
    low=cal_df[f'{t}_P05'].to_numpy(float)
    high=cal_df[f'{t}_P95'].to_numpy(float)
    ok=np.isfinite(y)&(y>0)&np.isfinite(low)&(low>0)&np.isfinite(high)&(high>0)
    if ok.sum()<MIN_TARGET_LABELS:raise ValueError(f'Calibration {t} has only {ok.sum()} labels')
    # One-sided worst-tail nonconformity on log10-scale; never fit on eval data.
    scores=np.maximum.reduce([np.log10(low[ok])-np.log10(y[ok]),
          np.log10(y[ok])-np.log10(high[ok]),np.zeros(int(ok.sum()))])
    n=len(scores);k=int(math.ceil((n+1)*0.90))
    if k>n:raise ValueError('Too few calibration labels for 90% target')
    return float(np.partition(scores,k-1)[k-1]),int(n)


def add_calibrated_intervals(df,qs,selected):
    result=df.copy()
    for t in selected:
        q=qs[t]['q_log10']
        result[f'{t}_P05_CAL']=10**np.clip(np.log10(result[f'{t}_P05'].to_numpy(float))-q,-12,12)
        result[f'{t}_P95_CAL']=10**np.clip(np.log10(result[f'{t}_P95'].to_numpy(float))+q,-12,12)
    return result


def summarize_metrics(df,stage,name,subset='ALL',calibrated=False,target_override=None):
    rows=[]
    for t in ([target_override] if target_override is not None else EXPERIMENTS[name]):
        y=df[f'{t}_Observed'].to_numpy(float)
        p=df[f'{t}_P50'].to_numpy(float)
        lo=df[f'{t}_P05'+('_CAL' if calibrated else '')].to_numpy(float)
        hi=df[f'{t}_P95'+('_CAL' if calibrated else '')].to_numpy(float)
        good=np.isfinite(y)&(y>0)&np.isfinite(p)&(p>0)&np.isfinite(lo)&(lo>0)&np.isfinite(hi)&(hi>0)&(hi>=lo)
        a,b,c,d=y[good],p[good],lo[good],hi[good]
        row=dict(Stage=stage,Model=name,Target=t,Subset=str(subset),
                 Interval_Type='CAL' if calibrated else 'RAW',N=int(good.sum()),
                 Invalid_Predictions=int((np.isfinite(y)&(y>0)).sum()-good.sum()))
        if len(a)==0:rows.append(row);continue
        resid=b-a
        ly,lp=np.log10(a),np.log10(b)
        alpha=.10
        width=d-c
        interval_score=width+(2/alpha)*(c-a)*(a<c)+(2/alpha)*(a-d)*(a>d)
        logwidth=np.log10(d)-np.log10(c)
        logscore=logwidth+(2/alpha)*(np.log10(c)-ly)*(a<c)+(2/alpha)*(ly-np.log10(d))*(a>d)
        logratio=np.log(b/a)
        medianlog=np.median(logratio)
        nll=df[f'{t}_NLL_log10'].to_numpy(float)[good]
        row.update(R2=float(r2_score(a,b)) if len(a)>1 else np.nan,
                   RMSE=float(np.sqrt(np.mean(resid**2))),MAE=float(np.mean(np.abs(resid))),
                   R2_log10=float(r2_score(ly,lp)) if len(a)>1 else np.nan,
                   RMSE_log10=float(np.sqrt(np.mean((lp-ly)**2))),
                   MAE_log10=float(np.mean(np.abs(lp-ly))),
                   Bias_raw=float(np.mean(resid)),Bias_log10=float(np.mean(lp-ly)),
                   MdSA_pct=float(100*np.expm1(np.median(np.abs(logratio)))),
                   SSPB_pct=float(100*np.sign(medianlog)*np.expm1(abs(medianlog))),
                   PI90_Coverage_pct=float(100*np.mean((a>=c)&(a<=d))),
                   PI90_MeanWidth=float(np.mean(width)),
                   PI90_MeanLogWidth=float(np.mean(logwidth)),
                   IntervalScore90=float(np.mean(interval_score)),
                   IntervalScore90_log10=float(np.mean(logscore)),
                   Mean_NLL_log10=float(np.nanmean(nll)) if np.isfinite(nll).any() else np.nan)
        rows.append(row)
    return rows


# ---------------------- TRAIN/TEST A COMPLETE PARTITION ---------------------
def run_partition(stage,name,selected,outer_fit_idx,eval_idx,source,folder,seed,split_seed=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    eval_idx=np.asarray(eval_idx,dtype=int)
    outer_fit_idx=np.asarray(outer_fit_idx,dtype=int)
    hash_fit=digest_indices(outer_fit_idx);hash_eval=digest_indices(eval_idx)
    cached=folder/'Predictions.csv';meta_file=folder/'Partition_Identity.json'
    ident=dict(version=VERSION,outer_fit_hash=hash_fit,eval_hash=hash_eval,
               name=name,stage=stage,selected=selected,member_seeds=SEEDS)
    if meta_file.exists() and json.loads(meta_file.read_text())!=ident:
        raise RuntimeError(f'Partition cache incompatible: {folder}')
    if cached.exists() and meta_file.exists():
        data=pd.read_csv(cached)
        if (len(data)==len(eval_idx) and np.array_equal(data.Source_Row_Index.to_numpy(int),eval_idx)):
            print('  [CACHE]',stage,name,folder.name)
            return data
    fit_idx,cal_idx=proper_fit_cal_split(outer_fit_idx,seed if split_seed is None else split_seed)
    pd.DataFrame({'ID':train.ID.iloc[np.r_[fit_idx,cal_idx]].to_numpy(),
                  'Split':['Fit']*len(fit_idx)+['Calibration']*len(cal_idx)}).to_csv(
                  folder/'Fit_Calibration_Assignment.csv',index=False)
    hp,epochs=tune(fit_idx,selected,folder/'Nested_HPO',
                  FINAL_HPO_TRIALS if stage=='Independent_Test' else OUTER_HPO_TRIALS,seed)
    (folder/'Selected_Hyperparameters.json').write_text(json.dumps(dict(hp=hp,epochs=epochs),indent=2))
    members=[]
    for i,s in enumerate(SEEDS,1):
        cp=folder/f'Member_{i:02d}_seed_{s}.pt'
        if cp.exists():
            c=torch.load(cp,map_location='cpu',weights_only=False)
            if (c['hp']!=hp or c['epochs']!=epochs or c['fit_hash']!=digest_indices(fit_idx)
                or c['targets']!=selected or c.get('seed')!=s or c.get('features')!=FEATURES):
                raise RuntimeError(f'Stale checkpoint {cp}')
            net=VariationalMoEMDN(len(FEATURES) if hp['input_mode']=='robust_raw' else len(FEATURES)+2,len(selected),hp).to(DEVICE)
            net.load_state_dict(c['state_dict']);pp=c['preprocessing']
        else:
            net,pp,_,_,hist=train_one(fit_idx,selected,hp,s,fixed_epochs=epochs)
            pd.DataFrame(hist).to_csv(folder/f'Member_{i:02d}_TrainingHistory.csv',index=False)
            torch.save(dict(state_dict={k:v.cpu().detach() for k,v in net.state_dict().items()},
                 hp=hp,epochs=epochs,fit_hash=digest_indices(fit_idx),
                 preprocessing=pp,targets=selected,seed=s,features=FEATURES),cp)
        net.eval();members.append((net,pp))
        print(f'  [{stage}] {name} {folder.name}: ensemble {i}/{len(SEEDS)}')
    # Calibration predictions are genuinely out-of-fit for every member.
    cal_df,cal_gates=predict_members(members,XTR,train,cal_idx,selected,seed=seed+17)
    cal_df.to_csv(folder/'Calibration_Predictions.csv',index=False)
    qs={}
    for t in selected:
        q,n=conformal_q(cal_df,t)
        qs[t]=dict(q_log10=q,N=n)
    (folder/'Calibration_Thresholds.json').write_text(json.dumps(qs,indent=2))
    use_x = XTR if source is train else XTE
    prediction,gate_usage=predict_members(members,use_x,source,eval_idx,selected,seed=seed+99)
    prediction=add_calibrated_intervals(prediction,qs,selected)
    (folder/'Expert_Usage.json').write_text(json.dumps(gate_usage,indent=2))
    prediction.to_csv(cached,index=False,float_format='%.12g')
    meta_file.write_text(json.dumps(ident,indent=2))
    return prediction


def save_stage(stage,frames,regional=False,has_folds=False):
    dest=OUT/stage
    metrics=[];regions=[];folds=[]
    for name,df in frames.items():
        for calibrated in [False,True]:
            metrics+=summarize_metrics(df,stage,name,calibrated=calibrated)
            if regional:
                for region,g in df.groupby('Region_ID'):
                    regions+=summarize_metrics(g,stage,name,subset=region,calibrated=calibrated)
            if has_folds:
                for fold,g in df.groupby('Fold'):
                    folds+=summarize_metrics(g,stage,name,subset=fold,calibrated=calibrated)
    pooled=pd.DataFrame(metrics)
    pooled.to_csv(dest/'Main_Pooled_Metrics.csv',index=False)
    if regional:pd.DataFrame(regions).to_csv(dest/'Regional_Metrics.csv',index=False)
    if has_folds:
        fold_table=pd.DataFrame(folds)
        fold_table.to_csv(dest/'Fold_Metrics.csv',index=False)
        numbers=['R2','RMSE','MAE','R2_log10','RMSE_log10','PI90_Coverage_pct',
                 'PI90_MeanWidth','IntervalScore90_log10']
        fold_table.groupby(['Model','Target','Interval_Type'])[numbers].agg(['mean','std']).to_csv(
                 dest/'Fold_Mean_SD.csv')
    print('\n',stage,'POOLED:')
    cols=['Model','Target','Interval_Type','N','R2','RMSE','MAE','PI90_Coverage_pct','PI90_MeanWidth','IntervalScore90_log10']
    print(pooled[cols].to_string(index=False))


def paired_joint_vs_individual(stage,frames):
    """Compare point accuracy and intervals on IDENTICAL evaluation IDs.
    This also produces a complete-case evaluation subset (without retraining).
    """
    joint=frames['Joint_PartialLabels']
    full_ids=set(joint.loc[joint[[t+'_Observed' for t in TARGETS]].notna().all(axis=1),
                           'Source_Row_Index'].astype(int))
    rows=[]
    for t in TARGETS:
        ind_name='Individual_'+t
        ind=frames[ind_name]
        keys=['Source_Row_Index',t+'_Observed',t+'_P05',t+'_P50',t+'_P95',
              t+'_P05_CAL',t+'_P95_CAL',t+'_NLL_log10']
        joined=ind[keys].merge(joint[keys],on='Source_Row_Index',
                               suffixes=('_IND','_JOINT'),validate='one_to_one')
        for comparison in ['TargetAvailable','ThreeTargetsObserved']:
            subset=joined if comparison=='TargetAvailable' else joined[
                joined.Source_Row_Index.astype(int).isin(full_ids)]
            for model_name,suffix in [(ind_name,'IND'),('Joint_PartialLabels','JOINT')]:
                d=pd.DataFrame({c:subset[c+'_'+suffix].to_numpy() for c in keys[1:]})
                for calibrated in [False,True]:
                    rows+=summarize_metrics(d,stage,model_name,subset=comparison,
                                            calibrated=calibrated,target_override=t)
    pd.DataFrame(rows).to_csv(OUT/'Comparisons'/f'{stage}_Paired_Joint_vs_Individual.csv',index=False)


# ------------------------------ EXECUTION -----------------------------------
CV_FRAMES={};LORO_FRAMES={};INDEP_FRAMES={}
if RUN_FIVEFOLD:
    cv=StratifiedGroupKFold(n_splits=N_FOLDS,shuffle=True,random_state=42)
    folds=list(cv.split(XTR,REG,GROUPS))
    assignments=np.full(len(train),-1)
    for fi,(_,b) in enumerate(folds,1):assignments[b]=fi
    if (assignments<0).any():raise RuntimeError('Outer CV incomplete')
    pd.DataFrame({'ID':train.ID,'Fold':assignments}).to_csv(OUT/'5Fold'/'Fold_Assignments.csv',index=False)
    for model_idx,(name,selected) in enumerate(EXPERIMENTS.items()):
        parts=[]
        for fold,(a,b) in enumerate(folds,1):
            if set(GROUPS[a]) & set(GROUPS[b]):raise RuntimeError('Outer CV group overlap')
            print(f'\n[5FOLD] {name} fold {fold}/{N_FOLDS}')
            data=run_partition('5Fold',name,selected,a,b,train,
                 OUT/'5Fold'/name/f'Fold_{fold}',seed=100+model_idx*1000+fold,split_seed=100+fold)
            data['Fold']=fold;parts.append(data)
        pooled=pd.concat(parts,ignore_index=True).sort_values('Source_Row_Index')
        if len(pooled)!=len(train) or pooled.Source_Row_Index.duplicated().any():
            raise RuntimeError('5-fold pooled predictions invalid')
        pooled.to_csv(OUT/'5Fold'/name/'Pooled_OOF.csv',index=False)
        CV_FRAMES[name]=pooled
    save_stage('5Fold',CV_FRAMES,regional=True,has_folds=True)
    paired_joint_vs_individual('5Fold',CV_FRAMES)

if RUN_LORO:
    for model_idx,(name,selected) in enumerate(EXPERIMENTS.items()):
        parts=[]
        for j,region in enumerate(REGIONS,1):
            a=np.flatnonzero(REG!=region);b=np.flatnonzero(REG==region)
            if set(GROUPS[a]) & set(GROUPS[b]):
                raise RuntimeError(f'Site group spans regions; inspect region labels at {region}')
            print(f'\n[LORO] {name} held-out {region} ({len(b)} observations)')
            data=run_partition('LORO',name,selected,a,b,train,
                 OUT/'LORO'/name/str(region),seed=5000+model_idx*1000+j,split_seed=5000+j)
            data['Held_Out_Region']=region;parts.append(data)
        pooled=pd.concat(parts,ignore_index=True).sort_values('Source_Row_Index')
        if len(pooled)!=len(train) or pooled.Source_Row_Index.duplicated().any():
            raise RuntimeError('LORO pooled predictions invalid')
        pooled.to_csv(OUT/'LORO'/name/'Pooled_LORO.csv',index=False)
        LORO_FRAMES[name]=pooled
    save_stage('LORO',LORO_FRAMES,regional=True)
    paired_joint_vs_individual('LORO',LORO_FRAMES)

if RUN_INDEPENDENT:
    for model_idx,(name,selected) in enumerate(EXPERIMENTS.items()):
        print(f'\n[INDEPENDENT] {name}')
        idx=np.arange(len(test))
        data=run_partition('Independent_Test',name,selected,np.arange(len(train)),
             idx,test,OUT/'Independent_Test'/name,seed=9000+model_idx*1000,split_seed=9000)
        data.to_csv(OUT/'Independent_Test'/name/'Independent_Predictions.csv',index=False)
        INDEP_FRAMES[name]=data
    save_stage('Independent_Test',INDEP_FRAMES,regional=True)
    paired_joint_vs_individual('Independent_Test',INDEP_FRAMES)

all_files=[OUT/s/'Main_Pooled_Metrics.csv' for s,ok in
           [('5Fold',RUN_FIVEFOLD),('LORO',RUN_LORO),('Independent_Test',RUN_INDEPENDENT)] if ok]
all_metrics=pd.concat([pd.read_csv(p) for p in all_files],ignore_index=True)
all_metrics.to_csv(OUT/'All_Stages_All_Metrics.csv',index=False)
print('\nCOMPLETE:',OUT)
print('Caution: this is an experimental NEW model; results may be worse than existing MDN or MoE.')
print('Caution: region-held-out coverage is empirical, NOT guaranteed by split calibration under shift.')
print('Caution: input satellite Rrs uncertainties are not automatically included in predictive intervals.')

# ---------------------- ADDITIONAL ERROR / PLOTTING EXPORTS -----------------
# Diagnostic only. Does not remove observations, alter predictions or refit models.
plot_parts=[]
for stage,frames in [('5Fold',CV_FRAMES),('LORO',LORO_FRAMES),('Independent_Test',INDEP_FRAMES)]:
    if not frames: continue
    top=[]
    for model_name,frame in frames.items():
        for target in EXPERIMENTS[model_name]:
            cols=[c for c in ['ID','Dataset_ID','Site_name','Region_ID','Region_Name',
                   'Latitude','Longitude','Source_Row_Index','Fold','Held_Out_Region'] if c in frame]
            d=frame[cols].copy()
            d.insert(0,'Stage',stage);d.insert(1,'Model',model_name);d.insert(2,'Target',target)
            for src,dst in [('Observed','Observed'),('P50','Predicted_P50'),
                            ('P05','Predicted_P05'),('P95','Predicted_P95'),
                            ('P05_CAL','Predicted_P05_CAL'),('P95_CAL','Predicted_P95_CAL'),
                            ('NLL_log10','NLL_log10')]:
                d[dst]=frame[f'{target}_{src}'].to_numpy()
            valid=np.isfinite(d.Observed)&np.isfinite(d.Predicted_P50)&(d.Observed>0)&(d.Predicted_P50>0)
            d['Residual_PredMinusObserved']=(d.Predicted_P50-d.Observed).where(valid)
            d['Absolute_Error']=d.Residual_PredMinusObserved.abs()
            d['Squared_Error']=d.Residual_PredMinusObserved**2
            d['Absolute_Log10_Error']=(np.log10(d.Predicted_P50.where(valid))-np.log10(d.Observed.where(valid))).abs()
            total=d.Squared_Error.sum()
            d['SSE_Contribution_pct']=100*d.Squared_Error/total if total>0 else np.nan
            d['PI90_Width']=d.Predicted_P95-d.Predicted_P05
            d['PI90_Width_CAL']=d.Predicted_P95_CAL-d.Predicted_P05_CAL
            top.append(d.loc[valid].nlargest(50,'Squared_Error'))
            plot_parts.append(d)
    if top:
        pd.concat(top,ignore_index=True).to_csv(OUT/'Diagnostics'/f'{stage}_Top50_Squared_Errors.csv',index=False)
if plot_parts:
    pd.concat(plot_parts,ignore_index=True).to_csv(OUT/'Plotting_Data_All_Stages.csv',index=False,float_format='%.12g')
