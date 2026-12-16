# PACE OCI | Ensemble Hyper-MoE-VAE V2 Corrected | deployment only
# Original architecture, preprocessing and training functions retained verbatim.
# No HPO, CV, LORO, independent-test reruns, P05/P95 or coverage metrics.
# Run from Jupyter: see the accompanying instructions in the chat.
# Dependencies: torch, numpy, pandas; netCDF4 for inference; rasterio for optional TIFF.
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
from datetime import date, timedelta
from contextlib import ExitStack
import os, gc, json, hashlib, random, warnings, re
import numpy as np
import pandas as pd

BASE = Path(os.environ.get('WQ_PROJECT_ROOT', '.'))
TRAIN_CSV = Path(os.environ.get('PACE_TRAIN_CSV', str(BASE / 'Data' / 'WQ_Final_master_Cleaned_Merged' / '01_TRAIN_6811_Final.csv')))
TEST_CSV = Path(os.environ.get('PACE_TEST_CSV', str(BASE / 'Data' / 'WQ_Final_master_Cleaned_Merged' / '02_TEST_1700_Final.csv')))
EVALUATION_ROOT = Path(os.environ.get('PACE_EVALUATION_ROOT', str(BASE / 'All_Model_results' / 'Hyper_Moe_Vae_V2' / 'V2_Corrected')))
HPO_PATH = EVALUATION_ROOT / 'HPO' / 'Final_Configurations.json'
OUT = EVALUATION_ROOT.parent / 'Final_Global_Deployment'
# Exact global daily PACE folder supplied by user.
INPUT_DIR = Path(os.environ.get('PACE_INPUT_DIR', str(BASE / 'Pace_Images_April')))
START, END = date(2026, 4, 1), date(2026, 4, 30)
MODE = 'individual'  # individual | joint | mixed (joint Chla, individual TSS/aCDOM)
TARGETS = ['Chla', 'TSS', 'aCDOM440']
EXPERIMENTS = {'Individual_Chla':['Chla'], 'Individual_TSS':['TSS'],
               'Individual_aCDOM440':['aCDOM440'], 'Joint_PartialLabels':TARGETS}
SEEDS = [42, 123, 2025, 7, 77, 314, 999, 17, 101, 2026]
N_EXPERTS, TOP_K = 4, 2
MC_DRAWS_PER_MEMBER = 12
PRED_BATCH, MIN_LABELS_TO_FIT = 512, 30
MIN_EPOCHS, MAX_EPOCHS, PATIENCE = 25, 260, 32
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ROWS = 8          # latitude strip size for reading global NetCDF
TOL_NM = 0.001   # strict effective-wavelength match; never silently interpolate
MIN_VALID_DAYS = 1
NODATA = np.float32(-9999)
UNITS = {'Chla':'mg m-3', 'TSS':'g m-3', 'aCDOM440':'m-1'}
VERSION = 'PACE_HMOE_V2_full8511_P50_20261214_v1'
HP_KEYS = {'width','latent','dropout','brightness','loss','batch_size','lr',
           'weight_decay','kl_weight','balance_weight','gate_noise'}
torch.set_num_threads(min(6, max(1, (os.cpu_count() or 2)//2)))
try:
    torch.use_deterministic_algorithms(True, warn_only=True)
except TypeError:
    pass
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

# ===== UNCHANGED FUNCTIONS FROM THE USER'S ORIGINAL MODEL =====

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


def fit_preprocess(idx, selected, hp):
    idx=np.asarray(idx,dtype=int)
    mu=[]; sd=[]
    for t in selected:
        j=TARGETS.index(t); y=YTR[idx,j][MTR[idx,j]]
        if len(y)<MIN_LABELS_TO_FIT: raise ValueError(f'Too few {t} labels in training split: {len(y)}')
        z=np.log10(y.astype(np.float64))
        mu.append(float(z.mean()));sd.append(float(max(z.std(),1e-5)))
    bn= B_TR[idx].astype(np.float64)
    return dict(targets=list(selected), log_mean=mu, log_std=sd,
                brightness_mean=bn.mean(axis=0).tolist(),
                brightness_sd=np.maximum(bn.std(axis=0),1e-5).tolist(),
                use_brightness=bool(hp['brightness']))


def prep_x(shape, brightness, norm):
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


# ===== DEPLOYMENT-ONLY DATA AND CHECKPOINT WORKFLOW =====
def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def identity_guard(folder, identity):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / 'Run_Identity.json'
    if p.exists():
        if json.loads(p.read_text(encoding='utf-8')) != identity:
            raise RuntimeError(f'Incompatible existing run: {folder}. Use a new folder.')
    elif any(folder.iterdir()):
        raise RuntimeError(f'Nonempty output directory without run identity: {folder}')
    else:
        write_json(p, identity)


def retrieval_plan(mode):
    if mode == 'individual':
        return {t:'Individual_'+t for t in TARGETS}
    if mode == 'joint':
        return {t:'Joint_PartialLabels' for t in TARGETS}
    if mode == 'mixed':
        return {'Chla':'Joint_PartialLabels', 'TSS':'Individual_TSS',
                'aCDOM440':'Individual_aCDOM440'}
    raise ValueError('MODE must be individual, joint, or mixed')


def load_hpo():
    if not HPO_PATH.is_file():
        raise FileNotFoundError(f'Original HPO JSON not found: {HPO_PATH}')
    cfg = json.loads(HPO_PATH.read_text(encoding='utf-8'))
    if set(cfg) != set(EXPERIMENTS):
        raise ValueError('HPO experiment names differ from the original code')
    for name, c in cfg.items():
        hp, ep = c['hyperparameters'], c['epochs']
        if set(hp) != HP_KEYS or not isinstance(ep, int) or not MIN_EPOCHS <= ep <= MAX_EPOCHS:
            raise ValueError(f'Invalid HPO configuration: {name}')
        if (hp['width'] not in (96,128,192,256) or hp['latent'] not in (8,16,32)
            or hp['dropout'] not in (0.,.05,.1,.2) or type(hp['brightness']) is not bool
            or hp['loss'] not in ('mae','huber') or hp['batch_size'] not in (128,256)
            or hp['gate_noise'] not in (.5,1.,1.5)):
            raise ValueError(f'HPO values outside original search space: {name}')
        for k, lo, hi in [('lr',8e-5,2e-3),('weight_decay',1e-7,1e-3),
                           ('kl_weight',1e-5,1e-2),('balance_weight',1e-4,.1)]:
            if not np.isfinite(hp[k]) or not lo <= hp[k] <= hi:
                raise ValueError(f'Invalid {k} for {name}')
    return cfg


def data_identity(bands, cfg):
    return dict(version=VERSION, train_sha256=sha256(TRAIN_CSV),
                test_sha256=sha256(TEST_CSV), hpo_sha256=sha256(HPO_PATH),
                bands=list(bands), seeds=SEEDS, experts=N_EXPERTS, top_k=TOP_K,
                configurations=cfg, torch=str(torch.__version__), numpy=np.__version__)


def load_development():
    global BANDS, S_TR, B_TR, YTR, MTR
    tr = pd.read_csv(TRAIN_CSV, low_memory=False, dtype={'ID':str})
    te = pd.read_csv(TEST_CSV, low_memory=False, dtype={'ID':str})
    if (len(tr), len(te)) != (6811,1700):
        raise ValueError(f'Expected 6811/1700 rows, got {len(tr)}/{len(te)}')
    if set(tr.columns) != set(te.columns):
        raise ValueError('CSV schemas differ; do not silently introduce missing columns')
    BANDS = sorted([c for c in tr if c.startswith('PACE_Rrs_')],
                   key=lambda c: float(c.split('PACE_Rrs_')[1]))
    if len(BANDS) != 127 or set(BANDS) != {c for c in te if c.startswith('PACE_Rrs_')}:
        raise ValueError('Expected 127 identical PACE_Rrs columns')
    waves = np.array([float(c.split('PACE_Rrs_')[1]) for c in BANDS])
    if not np.isfinite(waves).all() or not (np.diff(waves)>0).all():
        raise ValueError('Invalid model wavelengths')
    req = ['ID','Dataset_ID','Site_name','Latitude','Longitude','Region_ID']+TARGETS
    hashes = []
    for label, df in [('Train',tr),('Test',te)]:
        if set(req)-set(df): raise ValueError(f'{label}: missing required fields')
        if df.ID.isna().any() or df.ID.str.strip().eq('').any() or df.ID.str.strip().duplicated().any():
            raise ValueError(f'{label}: missing or duplicate IDs')
        if df.Region_ID.isna().any(): raise ValueError(f'{label}: missing Region_ID')
        for c in BANDS+TARGETS+['Latitude','Longitude']:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        x = df[BANDS].to_numpy(np.float64)
        if not np.isfinite(x).all() or (x<0).any():
            raise ValueError(f'{label}: negative/nonfinite raw Rrs; audit upstream')
        if (np.ptp(x,axis=1)<1e-12).any(): warnings.warn(f'{label}: constant spectrum')
        hashes.append(pd.util.hash_pandas_object(df[BANDS].round(12),index=False).to_numpy())
    if set(tr.ID.str.strip()) & set(te.ID.str.strip()):
        raise ValueError('Overlapping IDs in original train/test')
    if np.intersect1d(*hashes).size: raise ValueError('Overlapping rounded spectra in original train/test')
    if not set(te.Region_ID.astype(str)).issubset(set(tr.Region_ID.astype(str))):
        raise ValueError('Original test contains a region absent from train')
    full = pd.concat([tr,te],ignore_index=True)
    YTR,MTR = extract_y(full)
    S_TR,B_TR = spectral_shape_and_brightness(full)
    counts = pd.DataFrame({'Target':TARGETS,'Available_labels':MTR.sum(axis=0),
                           'Development_rows':len(full)})
    print(counts.to_string(index=False), flush=True)
    return full, counts


def checkpoint_path(name, number, seed):
    return OUT / 'Checkpoints' / name / f'Member_{number:02d}_seed_{seed}.pt'


def verify_checkpoint(ck, name, seed, bands, cfg, fingerprint):
    c = cfg[name]
    hp = c['hyperparameters']
    if (ck.get('hp') != hp or ck.get('epochs') != c['epochs'] or ck.get('seed') != seed
        or ck.get('bands') != bands or ck.get('targets') != EXPERIMENTS[name]
        or ck.get('deployment_identity') != fingerprint):
        raise RuntimeError(f'Incompatible checkpoint: {name}, seed {seed}')
    norm = ck['norm']
    if norm['targets'] != EXPERIMENTS[name] or norm['use_brightness'] != hp['brightness']:
        raise ValueError('Incompatible normalization metadata')
    for k, n in [('log_mean',len(EXPERIMENTS[name])),('log_std',len(EXPERIMENTS[name])),
                 ('brightness_mean',2),('brightness_sd',2)]:
        a = np.asarray(norm[k],dtype=float)
        if a.shape != (n,) or not np.isfinite(a).all() or ('std' in k and (a<=0).any()) or ('sd' in k and (a<=0).any()):
            raise ValueError(f'Invalid checkpoint normalization: {k}')
    if any(not torch.isfinite(v).all().item() for v in ck['weights'].values()):
        raise FloatingPointError('Nonfinite model weights')


def fingerprint_of(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def train_deployment(mode=MODE):
    """Read both original CSVs; fit selected ensembles from scratch with saved HPO."""
    plan = retrieval_plan(mode)
    cfg = load_hpo()
    full, counts = load_development()
    identity = data_identity(BANDS,cfg)
    folder = OUT / 'Checkpoints'
    identity_guard(folder,identity)
    fingerprint = fingerprint_of(identity)
    counts.to_csv(folder/'Deployment_Sample_Counts.csv',index=False)
    write_json(folder/'Final_Configurations.json',cfg)
    pd.DataFrame({'ID':full.ID,'Original_partition':['Train']*6811+['Test']*1700}).to_csv(
        folder/'Deployment_Observation_IDs.csv',index=False)
    idx = np.arange(len(full))
    print(f'Device={DEVICE}; deployment pool={len(full)}; mode={mode}',flush=True)
    for name in dict.fromkeys(plan.values()):
        selected=EXPERIMENTS[name]; hp=cfg[name]['hyperparameters']; ep=cfg[name]['epochs']
        print(f'\n{name}: {ep} epochs; {127+2*int(hp["brightness"])} inputs; '
              f'{MTR[:,[TARGETS.index(t) for t in selected]].any(axis=1).sum()} active rows',flush=True)
        for number,seed in enumerate(SEEDS,1):
            cp=checkpoint_path(name,number,seed); cp.parent.mkdir(parents=True,exist_ok=True)
            if cp.is_file():
                ck=torch.load(cp,map_location='cpu',weights_only=False)
                verify_checkpoint(ck,name,seed,BANDS,cfg,fingerprint)
                print(f'  Member {number:02d}/10 seed={seed}: already saved',flush=True)
                del ck
                continue
            print(f'  Training member {number:02d}/10 seed={seed}',flush=True)
            model,norm,_,_=train_model(idx,selected,hp,ep,seed)
            ck=dict(weights={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    hp=hp,epochs=ep,seed=seed,norm=norm,bands=BANDS,targets=selected,
                    deployment_identity=fingerprint)
            verify_checkpoint(ck,name,seed,BANDS,cfg,fingerprint)
            pd.DataFrame(model.training_history).to_csv(cp.with_name(cp.stem+'_Training_History.csv'),index=False)
            tmp=cp.with_suffix('.pt.tmp'); torch.save(ck,tmp); os.replace(tmp,cp)
            print(f'  Saved {cp.name}',flush=True)
            del ck,model;gc.collect()
            if DEVICE.type=='cuda':torch.cuda.empty_cache()
    print(f'Deployment checkpoints ready: {folder}',flush=True)


def load_ensembles(mode):
    cfg=load_hpo(); plan=retrieval_plan(mode)
    identity_path=OUT/'Checkpoints'/'Run_Identity.json'
    if not identity_path.is_file():raise FileNotFoundError('Run train_deployment() first')
    identity=json.loads(identity_path.read_text(encoding='utf-8'))
    bands=identity['bands']; current=data_identity(bands,cfg)
    if identity!=current:raise RuntimeError('Deployment training inputs/configuration have changed')
    fingerprint=fingerprint_of(identity)
    ensembles={}; hashes={}
    for name in dict.fromkeys(plan.values()):
        hp=cfg[name]['hyperparameters']; members=[]
        for number,seed in enumerate(SEEDS,1):
            cp=checkpoint_path(name,number,seed)
            if not cp.is_file():raise FileNotFoundError(f'Missing deployment member: {cp}')
            ck=torch.load(cp,map_location='cpu',weights_only=False)
            verify_checkpoint(ck,name,seed,bands,cfg,fingerprint)
            model=HyperMoEVAE(127+2*int(hp['brightness']),len(EXPERIMENTS[name]),hp)
            model.load_state_dict(ck['weights'],strict=True);model.to(DEVICE).eval()
            members.append((model,ck['norm'],seed));hashes[str(cp.relative_to(OUT))]=sha256(cp)
        ensembles[name]=members
    return bands,plan,ensembles,hashes

# ===== GLOBAL PACE L3M NETCDF INFERENCE (P50 ONLY) =====
def nc_dataset(*args,**kwargs):
    from netCDF4 import Dataset
    return Dataset(*args,**kwargs)


def finite_array(a):
    return np.asarray(np.ma.asarray(a,dtype=np.float64).filled(np.nan))


def inspect_nc(ds,bands):
    if 'Rrs' not in ds.variables:
        raise ValueError('Expected a root-level Rrs cube; supply a mapped PACE L3m Rrs NetCDF')
    v=ds.variables['Rrs']
    if len(v.dimensions)!=3:raise ValueError(f'Expected 3-D Rrs; found {v.dimensions}')
    if 'lat' not in ds.variables or 'lon' not in ds.variables:raise ValueError('Missing lat/lon coordinates')
    latvar,lonvar=ds.variables['lat'],ds.variables['lon']
    if latvar.ndim!=1 or lonvar.ndim!=1:raise ValueError('Expected rectilinear mapped coordinates, not L2 swath')
    lat,lon=finite_array(latvar[:]),finite_array(lonvar[:])
    ld,xd=latvar.dimensions[0],lonvar.dimensions[0]
    if ld not in v.dimensions or xd not in v.dimensions:raise ValueError('Rrs dimensions do not match lat/lon')
    wd=next(d for d in v.dimensions if d not in (ld,xd))
    candidates=[k for k in (wd,'wavelength_3d','wavelength','wavelengths')
                if k in ds.variables and ds.variables[k].dimensions==(wd,)]
    if not candidates:raise ValueError(f'No wavelength coordinate for {wd}')
    wv=ds.variables[candidates[0]];w=finite_array(wv[:])
    wu=str(getattr(wv,'units','')).lower().strip()
    if wu and wu not in ('nm','nanometer','nanometers','nanometre','nanometres'):
        raise ValueError(f'Expected wavelength in nm, found {wu}')
    if not np.isfinite(w).all() or len(np.unique(w))!=len(w):raise ValueError('Invalid wavelengths')
    units=str(getattr(v,'units','')).lower().replace(' ','').replace('**','^')
    if units and units not in ('sr^-1','sr-1','1/sr','sr^{-1}','sr⁻¹','steradian^-1','steradian-1'):
        raise ValueError(f'Expected Rrs in inverse steradians; found {units}')
    wanted=np.array([float(c.split('PACE_Rrs_')[1]) for c in bands])
    idx=np.argmin(np.abs(w[:,None]-wanted[None,:]),axis=0)
    err=np.abs(w[idx]-wanted)
    if np.max(err)>TOL_NM or len(set(idx))!=len(bands):
        raise ValueError(f'Wavelength audit failed: max nearest difference={err.max():.6f} nm; '
                         'inspect the official band mapping before using nominal wavelengths')
    # Require full global 4 km grid, not North America or another subset.
    if (len(lat),len(lon))!=(4320,8640):
        raise ValueError(f'Expected global 4 km grid 4320x8640; got {len(lat)}x{len(lon)}')
    for a,edge in [(lat,90.),(lon,180.)]:
        d=np.diff(a)
        if not np.isfinite(a).all() or not ((d>0).all() or (d<0).all()) or not np.allclose(np.abs(d),1/24,atol=4e-5,rtol=0):
            raise ValueError('Invalid/nonregular geographic coordinates')
        if abs(a.min()+edge-1/48)>5e-5 or abs(a.max()-edge+1/48)>5e-5:
            raise ValueError('Not the expected full -180..180 / -90..90 grid')
    order=tuple(v.dimensions.index(d) for d in (ld,xd,wd))
    return lat,lon,idx,order,float(err.max())


def discover_inputs(input_dir,start,end):
    root=Path(input_dir)
    if not root.is_dir():raise FileNotFoundError(root)
    dates=[start+timedelta(days=i) for i in range((end-start).days+1)]
    out={d:root/f'PACE_OCI.{d:%Y%m%d}.L3m.DAY.AOP.V3_2.4km.nc' for d in dates}
    missing=[str(p) for p in out.values() if not p.is_file() or p.stat().st_size==0]
    if missing:raise FileNotFoundError('Missing or empty daily files:\n'+'\n'.join(missing))
    return out


def read_strip(ds, layout, a,b):
    lat,lon,indices,order,_=layout
    v=ds.variables['Rrs']
    # Read contiguous band span to avoid netCDF4 fancy-index broadcasting.
    lo,hi=int(indices.min()),int(indices.max())+1
    slices=[slice(None)]*3; slices[order[0]]=slice(a,b);slices[order[2]]=slice(lo,hi)
    x=finite_array(v[tuple(slices)]).transpose(order)
    return np.take(x,indices-lo,axis=2)


def shape_brightness_array(x):
    # Numerically identical to original spectral_shape_and_brightness().
    x=np.asarray(x,dtype=np.float64)
    z=10.0*np.log(x+1e-5)
    shape=(1.0+9.0*(z-z.min(axis=1,keepdims=True))/np.maximum(np.ptp(z,axis=1,keepdims=True),1e-8)).astype(np.float32)
    bright=np.column_stack([np.log10(x.mean(axis=1)+1e-6),np.log10(x.max(axis=1)+1e-6)]).astype(np.float32)
    return shape,bright


@torch.no_grad()
def predict_batch(x,plan,ensembles,seed_key):
    shape,bright=shape_brightness_array(x)
    results={}
    for name,members in ensembles.items():
        draws=[]
        for model,norm,seed in members:
            # Reproducible independent draw streams per date, strip, batch and member.
            seed_all((int(seed_key)*1009+seed*9176+sum(map(ord,name)))%(2**32))
            xb=torch.from_numpy(prep_x(shape,bright,norm)).to(DEVICE)
            mu=np.asarray(norm['log_mean']);sd=np.asarray(norm['log_std'])
            for _ in range(MC_DRAWS_PER_MEMBER):
                p,_,_,_=model(xb,stochastic=True)
                draws.append((p.cpu().numpy()*sd+mu).astype(np.float32))
        # Exactly the original V2 definition: pooled latent-draw median in log10.
        log50=np.quantile(np.stack(draws,axis=0),.50,axis=0)
        p50=np.power(10,np.clip(log50,-12,12)).astype(np.float32)
        if not np.isfinite(p50).all():raise FloatingPointError('Nonfinite model prediction')
        for t in TARGETS:
            if plan[t]==name:results[t]=p50[:,EXPERIMENTS[name].index(t)]
    return results


def create_grid(ds,lat,lon,signature,kind):
    ds.createDimension('lat',len(lat));ds.createDimension('lon',len(lon))
    for name,vals,units in [('lat',lat,'degrees_north'),('lon',lon,'degrees_east')]:
        v=ds.createVariable(name,'f8',(name,));v[:]=vals;v.units=units
    ds.setncattr('Conventions','CF-1.8');ds.setncattr('run_signature',signature)
    ds.setncattr('statistic',kind);ds.setncattr('model','Ensemble Hyper-MoE-VAE V2 Corrected')
    ds.setncattr('development_pool',8511);ds.setncattr('uncertainty','Not produced; P50 only')
    for t in TARGETS:
        v=ds.createVariable(t+'_P50','f4',('lat','lon'),fill_value=NODATA,zlib=True,
                            complevel=4,shuffle=True,chunksizes=(min(ROWS,len(lat)),min(1024,len(lon))))
        v.units=UNITS[t];v.long_name=t+' concentration, '+kind
        if kind=='monthly_median_of_daily_P50':
            c=ds.createVariable(t+'_valid_days','u1',('lat','lon'),zlib=True,complevel=4,
                                chunksizes=(min(ROWS,len(lat)),min(1024,len(lon))))
            c.units='days';c.long_name='Number of finite daily P50 predictions'


def completed(path,signature,lat,lon):
    if not path.exists():return False
    with nc_dataset(path) as ds:
        if (getattr(ds,'run_signature',None)!=signature or getattr(ds,'complete',0)!=1
            or not np.array_equal(finite_array(ds['lat'][:]),lat)
            or not np.array_equal(finite_array(ds['lon'][:]),lon)
            or any(t+'_P50' not in ds.variables for t in TARGETS)):
            raise RuntimeError(f'Existing output incompatible/incomplete: {path}')
    return True


def write_day(path,source,d,layout,plan,ensembles,signature):
    lat,lon,*_=layout
    if completed(path,signature,lat,lon):
        print(f'{d}: already complete',flush=True);return
    tmp=path.with_suffix('.nc.tmp'); total=0;valid=0;negative=0;missing=0
    with nc_dataset(source) as src,nc_dataset(tmp,'w',format='NETCDF4') as dst:
        create_grid(dst,lat,lon,signature,'daily_P50')
        dst.setncattr('date',d.isoformat());dst.setncattr('source_file',str(source))
        dst.setncattr('pixel_policy','All 127 Rrs finite and nonnegative; others masked')
        dst.setncattr('retrieval_plan',json.dumps(plan))
        for a in range(0,len(lat),ROWS):
            b=min(a+ROWS,len(lat));cube=read_strip(src,layout,a,b)
            x=cube.reshape(-1,127); finite=np.isfinite(x).all(axis=1)
            good=finite&(x>=0).all(axis=1);ix=np.flatnonzero(good)
            total+=len(x);valid+=len(ix);missing+=int((~finite).sum());negative+=int((finite&~good).sum())
            result={t:np.full(len(x),NODATA,dtype=np.float32) for t in TARGETS}
            for j in range(0,len(ix),PRED_BATCH):
                q=ix[j:j+PRED_BATCH]
                pred=predict_batch(x[q],plan,ensembles,d.toordinal()*100000+a*100+j//PRED_BATCH)
                for t in TARGETS:result[t][q]=pred[t]
            for t in TARGETS:dst[t+'_P50'][a:b,:]=result[t].reshape(b-a,len(lon))
            if a%max(ROWS,256)==0: print(f'  {d}: rows {b}/{len(lat)}; valid pixels {valid:,}',flush=True)
        if valid==0:raise RuntimeError(f'{d}: no valid spectra; inspect satellite QC')
        dst.setncattr('total_pixels',total);dst.setncattr('valid_pixels',valid)
        dst.setncattr('missing_or_nonfinite_pixels',missing);dst.setncattr('negative_Rrs_pixels',negative)
        dst.setncattr('complete',1)
    os.replace(tmp,path)
    print(f'{d}: saved {path.name}, valid {valid:,}/{total:,}',flush=True)


def aggregate_month(path,daily,lat,lon,signature,min_valid_days):
    if completed(path,signature,lat,lon):print('Monthly median already complete',flush=True);return
    tmp=path.with_suffix('.nc.tmp')
    with ExitStack() as stack:
        sources=[stack.enter_context(nc_dataset(p)) for p in daily]
        dst=stack.enter_context(nc_dataset(tmp,'w',format='NETCDF4'))
        create_grid(dst,lat,lon,signature,'monthly_median_of_daily_P50')
        dst.setncattr('daily_files',json.dumps([p.name for p in daily]));dst.setncattr('minimum_valid_days',min_valid_days)
        dst.setncattr('start_date',sources[0].date);dst.setncattr('end_date',sources[-1].date)
        for t in TARGETS:
            for a in range(0,len(lat),ROWS):
                b=min(a+ROWS,len(lat))
                z=np.stack([finite_array(s[t+'_P50'][a:b,:]).astype(np.float32) for s in sources])
                n=np.isfinite(z).sum(axis=0)
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore',message='All-NaN slice encountered',category=RuntimeWarning)
                    med=np.nanmedian(z,axis=0)
                med[(n<min_valid_days)|~np.isfinite(med)]=NODATA
                dst[t+'_P50'][a:b,:]=med;dst[t+'_valid_days'][a:b,:]=n.astype(np.uint8)
            print(f'Monthly median complete: {t}',flush=True)
        dst.setncattr('complete',1)
    os.replace(tmp,path)


def predict_month(input_dir=INPUT_DIR,mode=MODE,start=START,end=END,min_valid_days=MIN_VALID_DAYS):
    """Require every requested daily global input; infer P50 and aggregate daily medians."""
    if input_dir is None:raise ValueError('Set input_dir to your actual global PACE NetCDF directory')
    if start>end or (start.year,start.month)!=(end.year,end.month):raise ValueError('Choose dates within one month')
    if not 1<=min_valid_days<=(end-start).days+1:raise ValueError('Invalid minimum days')
    files=discover_inputs(input_dir,start,end)
    bands,plan,ensembles,hashes=load_ensembles(mode)
    layouts={};reference=None
    for d,p in files.items():
        with nc_dataset(p) as ds:layout=inspect_nc(ds,bands)
        if reference is None:reference=layout[:2]
        elif not all(np.array_equal(x,y) for x,y in zip(reference,layout[:2])):
            raise ValueError(f'{p}: daily grid differs')
        layouts[d]=layout
        print(f'{d}: grid and 127-band audit passed; max delta={layout[-1]:.6f} nm',flush=True)
    identity=dict(version=VERSION,mode=mode,plan=plan,checkpoint_sha256=hashes,
                  files=[dict(date=d.isoformat(),path=str(p.resolve()),bytes=p.stat().st_size,
                              mtime_ns=p.stat().st_mtime_ns) for d,p in files.items()],
                  bands=bands,draws_per_member=MC_DRAWS_PER_MEMBER,rows=ROWS,batch=PRED_BATCH,
                  device=str(DEVICE),torch=str(torch.__version__),numpy=np.__version__,
                  tolerance_nm=TOL_NM,min_valid_days=min_valid_days)
    dest=OUT/'Global_Predictions'/f'{start:%Y%m%d}_{end:%Y%m%d}'/mode
    identity_guard(dest,identity); signature=fingerprint_of(identity)
    daily_dir=dest/'Daily';daily_dir.mkdir(exist_ok=True); daily=[]
    for d,p in files.items():
        target=daily_dir/f'PACE_HMOE_P50_{d:%Y%m%d}.nc'
        write_day(target,p,d,layouts[d],plan,ensembles,signature);daily.append(target)
    monthly=dest/f'PACE_HMOE_Median_{start:%Y%m%d}_{end:%Y%m%d}.nc'
    aggregate_month(monthly,daily,*reference,signature,min_valid_days)
    print(f'Global composite: {monthly}',flush=True)
    return monthly


def export_monthly_geotiffs(monthly):
    """Optional: one EPSG:4326 GeoTIFF per monthly target and valid-day counts."""
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.windows import Window
    monthly=Path(monthly);paths=[]
    with nc_dataset(monthly) as ds:
        if getattr(ds,'complete',0)!=1 or ds.statistic!='monthly_median_of_daily_P50':raise ValueError('Not a completed monthly composite')
        lat,lon=finite_array(ds['lat'][:]),finite_array(ds['lon'][:])
        dy,dx=abs(lat[1]-lat[0]),abs(lon[1]-lon[0]);h,w=len(lat),len(lon)
        transform=from_origin(lon.min()-dx/2,lat.max()+dy/2,dx,dy)
        for t in TARGETS:
            for suffix,is_count in [('_P50',False),('_valid_days',True)]:
                path=monthly.with_name(monthly.stem+'_'+t+suffix+'.tif')
                if path.exists():
                    with rasterio.open(path) as f:
                        if f.tags().get('source_signature')!=ds.run_signature or f.shape!=(h,w):raise RuntimeError(f'Incompatible GeoTIFF: {path}')
                    paths.append(path);continue
                tmp=path.with_name(path.stem+'.tmp.tif')
                with rasterio.open(tmp,'w',driver='GTiff',height=h,width=w,count=1,
                                   dtype='uint8' if is_count else 'float32',crs='EPSG:4326',
                                   transform=transform,nodata=None if is_count else float(NODATA),
                                   compress='deflate',tiled=True,blockxsize=256,blockysize=256,BIGTIFF='IF_SAFER') as f:
                    f.update_tags(source_signature=ds.run_signature,units='days' if is_count else UNITS[t])
                    for a in range(0,h,ROWS):
                        b=min(a+ROWS,h)
                        if lat[0]<lat[-1]:z=finite_array(ds[t+suffix][h-b:h-a,:])[::-1,:]
                        else:z=finite_array(ds[t+suffix][a:b,:])
                        if lon[0]>lon[-1]:z=z[:,::-1]
                        z=np.where(np.isfinite(z),z,0 if is_count else NODATA)
                        f.write(z.astype('uint8' if is_count else 'float32'),1,window=Window(0,a,w,b-a))
                os.replace(tmp,path);paths.append(path)
    return paths

# Intentionally no auto-execution: choose training or prediction in Jupyter.


def preflight(input_dir=INPUT_DIR,start=START,end=END):
    """Audit all requested NetCDF headers BEFORE expensive model training."""
    from netCDF4 import Dataset
    cfg=load_hpo()
    full,counts=load_development()
    files=discover_inputs(input_dir,start,end)
    rows=[]; reference=None
    for d,p in files.items():
        with Dataset(p) as ds:
            layout=inspect_nc(ds,BANDS)
            lat,lon,indices,order,error=layout
            if reference is None:reference=(lat,lon)
            elif not all(np.array_equal(x,y) for x,y in zip(reference,(lat,lon))):
                raise ValueError(f'{p}: inconsistent daily grid')
            # Read a small real strip to confirm data access and spectral axis layout.
            sample=read_strip(ds,layout,0,1)
            if sample.shape!=(1,len(lon),127):raise ValueError(f'{p}: unexpected Rrs strip shape')
            rows.append(dict(Date=d.isoformat(),File=p.name,Rows=len(lat),Columns=len(lon),
                             Matched_bands=len(indices),Max_wavelength_error_nm=error,
                             Rrs_dimensions=str(ds.variables['Rrs'].dimensions)))
        print(f'{d}: {len(lat)}x{len(lon)} | {len(indices)} bands | max delta {error:.6f} nm',flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT/'Global_PACE_Input_Audit.csv',index=False)
    return pd.DataFrame(rows)


def run_global(mode=MODE, first_day_only=False, run_training=True, export_tiffs=True):
    """Run audit, deployment training, daily P50 inference and temporal median."""
    end=START if first_day_only else END
    if export_tiffs:
        import rasterio  # verify dependency before starting expensive work
    preflight(INPUT_DIR,START,end)
    if run_training:train_deployment(mode=mode)
    monthly=predict_month(input_dir=INPUT_DIR,mode=mode,start=START,end=end,
                          min_valid_days=MIN_VALID_DAYS)
    if export_tiffs:
        for path in export_monthly_geotiffs(monthly):print(path,flush=True)
    return monthly


# Run the entire workflow in one cell.
monthly_file = run_global(mode="individual", first_day_only=False, run_training=True, export_tiffs=True)
print("Final monthly composite:", monthly_file)
