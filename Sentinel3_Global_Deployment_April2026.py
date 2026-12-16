# SENTINEL-3A/B OLCI | Ensemble Hyper-MoE-VAE V2 Corrected
# April 2026 global 1/90-degree deployment | 21 features | individual ensembles
# One Jupyter cell or .py file. Run only one instance at a time.
# Existing benchmarking results and daily mosaics are READ ONLY.
# Dependencies: torch, numpy, pandas, netCDF4; rasterio for optional GeoTIFFs.
# If torch has previously failed to import, restart the Jupyter kernel first.
# Import torch before other numerical libraries (Windows DLL issue mitigation).
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import TensorDataset, DataLoader
except (OSError, ImportError) as exc:
    raise RuntimeError('PyTorch cannot load. Restart the kernel and test import torch alone. '
                       'If shm.dll still fails, repair the PyTorch environment before running. '
                       'No training or prediction has started.') from exc
from pathlib import Path
from datetime import date, timedelta
from contextlib import ExitStack
import os, gc, json, hashlib, random, warnings, shutil, time
import numpy as np
import pandas as pd

BASE = Path(os.environ.get('WQ_PROJECT_ROOT', '.'))
DATA = BASE / 'Data' / 'WQ_Final_master_Cleaned_Merged' / 'Sentinel3_ Harmonized' / 'Final_Datasets' / 'Train_test_bands_F'
TRAIN_CSV = Path(os.environ.get('OLCI_TRAIN_CSV', str(DATA / '01_TRAIN_6810_OLCI_21Features_Final.csv')))
TEST_CSV = Path(os.environ.get('OLCI_TEST_CSV', str(DATA / '02_TEST_1700_OLCI_21Features_Final.csv')))
EVALUATION_ROOT = Path(os.environ.get('OLCI_EVALUATION_ROOT', str(BASE / 'All_Model_Results_Sentinel' / 'Hyper_Moe_Vae_V2' / 'V2_Corrected')))
HPO_PATH = EVALUATION_ROOT / 'HPO' / 'Final_Configurations.json'
OUT = BASE / 'All_Model_Results_Sentinel' / 'Hyper_Moe_Vae_V2' / 'Final_Global_Deployment'
INPUT_DIR = BASE / 'Sentinel_3_Images_April' / 'Global Dailty Mosaic' / '30_Day_April_sentinel_3_B'
START, END = date(2026,4,1), date(2026,4,30)

# FIRST RUN: process April 1 at full native output grid, then stop.
# After examining April 1, change FIRST_DAY_ONLY=False and rerun this cell.
# Checkpoints and the verified first-day prediction will be reused.
FIRST_DAY_ONLY = True
BENCHMARK_ONLY = False  # True: stop after saved checkpoints and a real-pixel throughput test.
EXPORT_MONTHLY_TIFFS = True
# A minimum of 1 valid day preserves coverage, as in PACE. Counts are saved.
MIN_VALID_DAYS = 1
# No uncertainty interval products: P50 estimator still uses all 120 draws.
TARGETS = ['Chla','TSS','aCDOM440']
EXPERIMENTS = {'Individual_Chla':['Chla'], 'Individual_TSS':['TSS'],
               'Individual_aCDOM440':['aCDOM440'], 'Joint_PartialLabels':TARGETS}
PLAN = {t:'Individual_'+t for t in TARGETS}
SEEDS = [42,123,2025,7,77,314,999,17,101,2026]
N_EXPERTS, TOP_K = 4, 2
MC_DRAWS_PER_MEMBER = 12
MIN_LABELS_TO_FIT = 30
MIN_EPOCHS, MAX_EPOCHS, PATIENCE = 25,260,32
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# Tile sizes match the existing compressed mosaic layout; no spatial downsampling.
TILE_ROWS, TILE_COLS = 64, 1024
PRED_BATCH = 2048 if DEVICE.type=='cuda' else 512
CPD = 90
NY, NX = 180*CPD, 360*CPD
NODATA = np.float32(-9999)
FLAG_FILL = np.uint8(255)
MIN_FREE_GB = 15.0  # emergency disk floor, NOT total estimated storage
VERSION = 'OLCI_V2_full8510_P50_20261214_v1'
UNITS = {'Chla':'mg m-3','TSS':'g m-3','aCDOM440':'m-1'}
BANDS = [
    'OLCI_Rrs_412.500','OLCI_Rrs_442.500','OLCI_Rrs_490.000',
    'OLCI_Rrs_510.000','OLCI_Rrs_560.000','OLCI_Rrs_620.000',
    'OLCI_Rrs_665.000','OLCI_Rrs_673.750','OLCI_Rrs_681.250'
]
FORMULAS = {
    'BR_560_665':'R560/R665','BR_490_560':'R490/R560','BR_443_490':'R443/R490',
    'BR_620_560':'R620/R560','BR_412_443':'R412/R443','MBR_OC4':'max(R443,R490,R510)/R560',
    'LH_560':'R560-0.6*R490-0.4*R665','LH_620':'R620-(3/7)*R560-(4/7)*R665',
    'LH_674':'R674-(6/13)*R665-(7/13)*R681','CI':'R560-(42/89)*R443-(47/89)*R665',
    'NFHI_1':'R681/R560','NFHI_2':'R681/R674'
}
ENGINEERED_FEATURES = list(FORMULAS)
FEATURES = BANDS + ENGINEERED_FEATURES
HP_KEYS = {'width','latent','dropout','brightness','loss','batch_size','lr','weight_decay','kl_weight','balance_weight','gate_noise'}
DEST = OUT / 'Global_Predictions' / '20260401_20260430' / 'individual'
DAILY_DIR = DEST / 'Daily'
QC_DIR = DEST / 'QC'
CK_DIR = OUT / 'Checkpoints'

# Original deterministic settings for training, no mixed precision or TF32.
torch.set_num_threads(min(6, max(1,(os.cpu_count() or 2)//2)))
try:
    torch.use_deterministic_algorithms(True,warn_only=True)
except TypeError:
    pass
if DEVICE.type=='cuda':
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

# ===== ORIGINAL SENTINEL-3 FUNCTIONS (copied without modification) =====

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

# ===== DEPLOYMENT PREFLIGHT AND DATA =====
def nc_dataset(*args,**kwargs):
    from netCDF4 import Dataset
    return Dataset(*args,**kwargs)


def write_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def identity_guard(folder,identity):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    p=folder/'Run_Identity.json'
    if p.exists():
        if json.loads(p.read_text(encoding='utf-8'))!=identity:
            raise RuntimeError(f'Run identity mismatch: {folder}. Do not mix incompatible outputs.')
    elif any(folder.iterdir()):
        raise RuntimeError(f'Nonempty directory without run identity: {folder}')
    else:
        write_json(p,identity)


def free_space():
    gb=shutil.disk_usage(OUT).free/1e9
    if gb<MIN_FREE_GB:
        raise OSError(f'Only {gb:.2f} GB free. Free disk space before continuing.')
    return gb


def load_hpo():
    cfg=json.loads(HPO_PATH.read_text(encoding='utf-8-sig'))
    if set(cfg)!=set(EXPERIMENTS):raise ValueError('Missing/unexpected HPO experiment')
    for name,c in cfg.items():
        hp,ep=c['hyperparameters'],c['epochs']
        if set(hp)!=HP_KEYS or type(ep)!=int or not MIN_EPOCHS<=ep<=MAX_EPOCHS:
            raise ValueError(f'Invalid HPO keys/epochs: {name}')
        if (hp['width'] not in (96,128,192,256) or hp['latent'] not in (8,16,32)
            or hp['dropout'] not in (0.,.05,.1,.2) or type(hp['brightness']) is not bool
            or hp['loss'] not in ('mae','huber') or hp['batch_size'] not in (128,256)
            or hp['gate_noise'] not in (.5,1.,1.5)):
            raise ValueError(f'HPO value outside original search space: {name}')
        for k,lo,hi in [('lr',8e-5,2e-3),('weight_decay',1e-7,1e-3),
                        ('kl_weight',1e-5,1e-2),('balance_weight',1e-4,.1)]:
            if not np.isfinite(hp[k]) or not lo<=hp[k]<=hi:raise ValueError(f'Invalid {k}: {name}')
        selected=EVALUATION_ROOT/'Independent_Test'/name/'Selected_Config.json'
        if json.loads(selected.read_text(encoding='utf-8-sig'))!=c:
            raise ValueError(f'Final HPO differs from independent-test configuration: {name}')
    return cfg


def load_development(cfg):
    global S_TR,B_TR,YTR,MTR,RANGE_LO,RANGE_HI
    tr=pd.read_csv(TRAIN_CSV,low_memory=False,dtype={'ID':str})
    te=pd.read_csv(TEST_CSV,low_memory=False,dtype={'ID':str})
    if (len(tr),len(te))!=(6810,1700):raise ValueError(f'Wrong CSV sizes: {len(tr)}/{len(te)}')
    if set(tr.columns)!=set(te.columns):raise ValueError('Train/test schemas differ')
    req=['ID','Dataset_ID','Site_name','Latitude','Longitude','Region_ID']+FEATURES+TARGETS
    hashes=[]
    for label,df in [('Train',tr),('Test',te)]:
        if set(req)-set(df):raise ValueError(f'{label}: missing {set(req)-set(df)}')
        if [c for c in df if c in FEATURES]!=FEATURES:raise ValueError(f'{label}: feature order mismatch')
        if df.ID.isna().any() or df.ID.str.strip().eq('').any() or df.ID.str.strip().duplicated().any():
            raise ValueError(f'{label}: missing/duplicate ID')
        if df.ID.str.strip().eq('GID_7323').any():raise ValueError('Excluded GID_7323 still present')
        if df.Region_ID.isna().any():raise ValueError(f'{label}: missing region')
        for c in FEATURES+TARGETS+['Latitude','Longitude']:
            df[c]=pd.to_numeric(df[c],errors='coerce')
        x=df[FEATURES].to_numpy(np.float64)
        if not np.isfinite(x).all() or (x[:,:len(BANDS)]<0).any():raise ValueError(f'{label}: invalid inputs')
        if (np.ptp(x[:,:len(BANDS)],axis=1)<1e-12).any():warnings.warn(f'{label}: constant Rrs spectrum')
        hashes.append(pd.util.hash_pandas_object(df[BANDS].round(12),index=False).to_numpy())
    if set(tr.ID.str.strip())&set(te.ID.str.strip()) or np.intersect1d(*hashes).size:
        raise ValueError('Train/test overlap in IDs or rounded Rrs')
    if not set(te.Region_ID.astype(str)).issubset(set(tr.Region_ID.astype(str))):
        raise ValueError('Test region absent from train')
    identity=json.loads((EVALUATION_ROOT/'QC'/'Run_Identity.json').read_text(encoding='utf-8-sig'))
    expected=dict(version='OLCI_MoEVAE_V2_Corrected_21Features_6810',
                  train_sha256=sha256(TRAIN_CSV),test_sha256=sha256(TEST_CSV),bands=BANDS,
                  features=FEATURES,engineered_scaling='training_median_IQR_no_clip',
                  seeds=SEEDS,experts=N_EXPERTS,top_k=TOP_K,mc_draws=MC_DRAWS_PER_MEMBER)
    for k,v in expected.items():
        if identity.get(k)!=v:raise ValueError(f'Original benchmark identity mismatch: {k}')
    full=pd.concat([tr,te],ignore_index=True)
    YTR,MTR=extract_y(full)
    S_TR,B_TR=spectral_shape_and_brightness(full)
    S_TR=np.column_stack([S_TR,full[ENGINEERED_FEATURES].to_numpy(np.float64)])
    x=full[FEATURES].to_numpy(np.float64)
    RANGE_LO,RANGE_HI=x.min(axis=0),x.max(axis=0)
    counts=pd.DataFrame({'Target':TARGETS,'Train_labels':extract_y(tr)[1].sum(axis=0),
                         'Test_labels':extract_y(te)[1].sum(axis=0),'Deployment_labels':MTR.sum(axis=0)})
    print(counts.to_string(index=False),flush=True)
    deployment_identity=dict(version=VERSION,benchmark=expected,hpo_sha256=sha256(HPO_PATH),
        configurations=cfg,plan=PLAN,development_rows=len(full),torch=str(torch.__version__),
        numpy=np.__version__,training_device=str(DEVICE),
        device_name=torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else 'CPU')
    return full,counts,deployment_identity


def read_float(var,sl):
    return np.ma.asarray(var[sl],dtype=np.float32).filled(np.nan)


def read_flag(var,sl):
    return np.ma.asarray(var[sl],dtype=np.uint8).filled(FLAG_FILL)


def discover_inputs():
    paths={START+timedelta(days=i):INPUT_DIR/f'S3AB_OLCI_Global_{START+timedelta(days=i):%Y%m%d}_1p2km_AreaWeighted_21Features.nc'
           for i in range((END-START).days+1)}
    missing=[str(p) for p in paths.values() if not p.is_file() or p.stat().st_size==0]
    if missing:raise FileNotFoundError('Missing daily mosaics:\n'+'\n'.join(missing))
    return paths


def inspect_nc(ds,d):
    if int(getattr(ds,'processing_complete',0))!=1:raise ValueError('Incomplete mosaic')
    if getattr(ds,'time_coverage_start','')!=d.isoformat()+'T00:00:00Z' or getattr(ds,'time_coverage_end','')!=(d+timedelta(days=1)).isoformat()+'T00:00:00Z':
        raise ValueError('Mosaic UTC date mismatch')
    if getattr(ds,'platform','')!='Sentinel-3A Sentinel-3B':raise ValueError('Expected combined S3A/B mosaic')
    if json.loads(ds.feature_order)!=FEATURES:raise ValueError('Mosaic feature order mismatch')
    if getattr(ds,'version','')!='S3AB_footprint_area_V2.1':raise ValueError('Unexpected mosaic processing version')
    lat=np.asarray(ds['lat'][:],dtype=np.float64);lon=np.asarray(ds['lon'][:],dtype=np.float64)
    if lat.shape!=(NY,) or lon.shape!=(NX,) or not np.allclose(lat,90-(np.arange(NY)+.5)/CPD,atol=1e-8,rtol=0) or not np.allclose(lon,-180+(np.arange(NX)+.5)/CPD,atol=1e-8,rtol=0):
        raise ValueError('Unexpected global 1/90-degree cell-center grid')
    for name in FEATURES+['valid_21_features','model_eligible','near_zero_denominator']:
        if name not in ds.variables or ds[name].dimensions!=('lat','lon'):
            raise ValueError(f'Missing or incompatible variable: {name}')
    for name in BANDS:
        v=ds[name]
        if v.units!='sr^-1' or abs(float(v.nominal_model_wavelength_nm)-float(name.split('_')[-1]))>1e-6:
            raise ValueError(f'Wavelength/units mismatch: {name}')
    for name,formula in FORMULAS.items():
        if ds[name].formula!=formula or ds[name].units!=('sr^-1' if name.startswith('LH_') or name=='CI' else '1'):
            raise ValueError(f'Engineered feature formula/units mismatch: {name}')
    qc=json.loads(ds.daily_qc)
    if qc.get('date')!=d.isoformat() or not 0<int(qc['model_eligible_cells'])<=NY*NX:
        raise ValueError('Missing or inconsistent mosaic QC')
    return lat,lon,qc


def preflight():
    paths=discover_inputs();ref=None;records=[]
    for d,p in paths.items():
        with nc_dataset(p,'r') as ds:
            lat,lon,qc=inspect_nc(ds,d)
            if ref is None:ref=(lat,lon)
            elif not np.array_equal(ref[0],lat) or not np.array_equal(ref[1],lon):raise ValueError('Daily grid mismatch')
            sig=str(ds.run_signature)
        st=p.stat()
        records.append(dict(date=d.isoformat(),path=str(p.resolve()),bytes=st.st_size,mtime_ns=st.st_mtime_ns,
            mosaic_signature=sig,eligible_cells=int(qc['model_eligible_cells']),rows=NY,columns=NX,features=len(FEATURES)))
        print(f'{d}: header passed | {int(qc["model_eligible_cells"]):,} eligible pixels',flush=True)
    return paths,ref,records

# ===== REFIT ALL 8,510 OBSERVATIONS (NO HPO OR BENCHMARK RERUN) =====
def checkpoint_path(name,i,seed):
    return CK_DIR/name/f'Member_{i:02d}_seed_{seed}.pt'


def verify_checkpoint(ck,name,seed,cfg,signature):
    c=cfg[name]; hp=c['hyperparameters']; targets=EXPERIMENTS[name]
    expect=dict(hp=hp,epochs=c['epochs'],seed=seed,norm=None,bands=BANDS,features=FEATURES,
                targets=targets,deployment_identity=signature)
    for k,v in expect.items():
        if k!='norm' and ck.get(k)!=v:raise ValueError(f'Checkpoint mismatch {name}/{seed}: {k}')
    n=ck['norm']
    if n['targets']!=targets or n['feature_names']!=FEATURES or n['use_brightness']!=hp['brightness']:
        raise ValueError('Checkpoint normalization identity mismatch')
    for k,size in [('log_mean',len(targets)),('log_std',len(targets)),('brightness_mean',2),('brightness_sd',2),
                   ('engineered_center',12),('engineered_scale',12)]:
        a=np.asarray(n[k],dtype=float)
        if a.shape!=(size,) or not np.isfinite(a).all() or (k in ('log_std','brightness_sd','engineered_scale') and (a<=0).any()):
            raise ValueError(f'Invalid checkpoint normalizer: {k}')
    if any(not torch.isfinite(v).all().item() for v in ck['weights'].values()):raise ValueError('Nonfinite checkpoint weights')


def load_member(cp,name,seed,cfg,signature):
    # Only loads files produced by this deployment, never unrelated pickle files.
    ck=torch.load(cp,map_location='cpu',weights_only=True)
    verify_checkpoint(ck,name,seed,cfg,signature)
    hp=ck['hp'];model=HyperMoEVAE(len(FEATURES)+2*int(hp['brightness']),len(EXPERIMENTS[name]),hp)
    model.load_state_dict(ck['weights'],strict=True)
    return model.to(DEVICE).eval(),ck['norm'],seed


def train_deployment(full,counts,cfg,identity):
    identity_guard(CK_DIR,identity);sig=fingerprint(identity)
    counts.to_csv(CK_DIR/'Deployment_Sample_Counts.csv',index=False)
    pd.DataFrame({'ID':full.ID,'Original_partition':['Train']*6810+['Test']*1700}).to_csv(CK_DIR/'Deployment_Observation_IDs.csv',index=False)
    pd.DataFrame({'Feature':FEATURES,'Minimum':RANGE_LO,'Maximum':RANGE_HI}).to_csv(CK_DIR/'Deployment_Feature_Range.csv',index=False)
    write_json(CK_DIR/'Final_Configurations.json',cfg)
    idx=np.arange(len(full));ensembles={};hashes={}
    for name in PLAN.values():
        c=cfg[name];hp=c['hyperparameters'];selected=EXPERIMENTS[name];members=[]
        print(f'\n{name} | {c["epochs"]} epochs | {len(FEATURES)+2*int(hp["brightness"])} inputs',flush=True)
        for i,seed in enumerate(SEEDS,1):
            cp=checkpoint_path(name,i,seed);cp.parent.mkdir(parents=True,exist_ok=True)
            if not cp.is_file():
                print(f'  Training {i}/10 | seed {seed}',flush=True)
                model,norm,_,_=train_model(idx,selected,hp,c['epochs'],seed)
                ck=dict(weights={k:v.detach().cpu() for k,v in model.state_dict().items()},hp=hp,
                        epochs=c['epochs'],seed=seed,norm=norm,bands=BANDS,features=FEATURES,
                        targets=selected,deployment_identity=sig)
                verify_checkpoint(ck,name,seed,cfg,sig)
                pd.DataFrame(model.training_history).to_csv(cp.with_name(cp.stem+'_Training_History.csv'),index=False)
                tmp=cp.with_suffix('.pt.tmp');torch.save(ck,tmp);os.replace(tmp,cp)
                del model,ck;gc.collect()
            else:print(f'  Reusing {i}/10 | seed {seed}',flush=True)
            members.append(load_member(cp,name,seed,cfg,sig));hashes[str(cp.relative_to(OUT))]=sha256(cp)
        ensembles[name]=members
    return ensembles,hashes

# ===== P50 INFERENCE: EXACT MODEL OPERATIONS, VECTORIZED LATENT DRAWS =====
def shape_brightness_array(x):
    # Same arithmetic and precision as spectral_shape_and_brightness(),
    # followed by the 12 original, untransformed engineered inputs.
    x=np.asarray(x,dtype=np.float64)
    r=x[:,:len(BANDS)]
    z=10.0*np.log(r+1e-5)
    shape=(1.0+9.0*(z-z.min(axis=1,keepdims=True))/np.maximum(np.ptp(z,axis=1,keepdims=True),1e-8)).astype(np.float32)
    bright=np.column_stack([np.log10(r.mean(axis=1)+1e-6),np.log10(r.max(axis=1)+1e-6)]).astype(np.float32)
    return np.column_stack([shape,x[:,len(BANDS):]]),bright


@torch.inference_mode()
def member_draws(model,xb,draws,generator=None,epsilons=None):
    # Original eval-mode gate: no gate noise, no dropout. Only top-2 have nonzero weight.
    # Encode each selected expert once, then decode all independent latent draws.
    # Equivalent predictive distribution to repeated original forward(stochastic=True).
    # Random-number consumption order changes; not bit-identical to repeated forwards.
    if model.training:raise RuntimeError('Inference requires eval mode')
    best,ids=torch.topk(model.gate(xb),k=TOP_K,dim=1)
    w=torch.zeros((len(xb),N_EXPERTS),device=xb.device,dtype=xb.dtype)
    w.scatter_(1,ids,F.softmax(best,dim=1))
    dout=model.experts[0].decoder[-1].out_features
    out=torch.zeros((draws,len(xb),dout),device=xb.device,dtype=xb.dtype)
    for k,expert in enumerate(model.experts):
        ii=torch.nonzero(w[:,k]>0,as_tuple=True)[0]
        if not ii.numel():continue
        h=expert.encoder(xb[ii]);mu=expert.mu(h);lv=expert.logvar(h).clamp(-10.,6.)
        if epsilons is None:
            eps=torch.randn((draws,len(ii),mu.shape[1]),device=xb.device,dtype=xb.dtype,generator=generator)
        else:eps=epsilons[k][:,ii,:]
        z=mu[None]+torch.exp(.5*lv)[None]*eps
        p=expert.decoder(z.reshape(-1,mu.shape[1])).reshape(draws,len(ii),dout)
        out[:,ii,:]=out[:,ii,:]+p*w[ii,k][None,:,None]
    return out


def stream_seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:8],'little')%(2**63-1)


@torch.inference_mode()
def predict_batch(x,ensembles,key):
    shape,bright=shape_brightness_array(x);results={}
    for target,name in PLAN.items():
        draws=[]
        for model,norm,seed in ensembles[name]:
            xb=torch.from_numpy(prep_x(shape,bright,norm)).to(DEVICE)
            g=torch.Generator(device=DEVICE);g.manual_seed(stream_seed(key,name,seed))
            p=member_draws(model,xb,MC_DRAWS_PER_MEMBER,generator=g).cpu().numpy()
            z=(p*np.asarray(norm['log_std'])+np.asarray(norm['log_mean'])).astype(np.float32)
            if not np.isfinite(z).all():raise FloatingPointError(f'Nonfinite latent draws: {target}')
            draws.append(z)
        log50=np.quantile(np.concatenate(draws,axis=0),.50,axis=0)[:,0]
        # Original V2-Corrected estimator and overflow guard; no range clipping.
        results[target]=np.power(10,np.clip(log50,-12,12)).astype(np.float32)
        if not np.isfinite(results[target]).all() or (results[target]<=0).any():raise FloatingPointError('Invalid P50')
    return results


def self_test(cfg):
    # Compare original dataframe preprocessing and deployment array preprocessing.
    rng=np.random.default_rng(42)
    x=np.column_stack([rng.uniform(.0001,.03,(17,9)),rng.normal(size=(17,12))])
    a,b=spectral_shape_and_brightness(pd.DataFrame(x,columns=FEATURES))
    aa,bb=shape_brightness_array(x)
    np.testing.assert_array_equal(np.column_stack([a,x[:,9:]]),aa);np.testing.assert_array_equal(b,bb)
    # Fixed random draws: compare sparse/vectorized decoder with dense original
    # expert equations and weighted output, including non-selected experts.
    with torch.inference_mode():
        for name in PLAN.values():
            hp=cfg[name]['hyperparameters'];dim=21+2*int(hp['brightness'])
            model=HyperMoEVAE(dim,1,hp).to(DEVICE).eval()
            xb=torch.from_numpy(rng.normal(size=(17,dim)).astype(np.float32)).to(DEVICE)
            eps=torch.from_numpy(rng.normal(size=(N_EXPERTS,3,len(xb),hp['latent'])).astype(np.float32)).to(DEVICE)
            best,ids=torch.topk(model.gate(xb),k=TOP_K,dim=1)
            w=torch.zeros_like(model.gate(xb)).scatter(1,ids,F.softmax(best,dim=1))
            dense=[]
            for k,e in enumerate(model.experts):
                h=e.encoder(xb);mu=e.mu(h);lv=e.logvar(h).clamp(-10.,6.)
                dense.append(torch.stack([e.decoder(mu+torch.exp(.5*lv)*eps[k,i]) for i in range(3)]))
            expected=(torch.stack(dense,dim=2)*w[None,:,:,None]).sum(dim=2)
            actual=member_draws(model,xb,3,epsilons=eps)
            torch.testing.assert_close(actual,expected,rtol=2e-5,atol=3e-6)
            zero=torch.zeros_like(eps)
            torch.testing.assert_close(member_draws(model,xb,3,epsilons=zero)[0],model(xb,stochastic=False)[0],rtol=2e-5,atol=3e-6)
    print('Synthetic preprocessing and vectorized P50 forward-equivalence checks PASSED.',flush=True)

# ===== FULL RESOLUTION DAILY OUTPUT =====
def tile_options(lat,lon):
    return dict(zlib=True,complevel=4,shuffle=True,chunksizes=(min(TILE_ROWS,len(lat)),min(TILE_COLS,len(lon))))


def create_grid(ds,lat,lon,kind,signature):
    ds.createDimension('lat',len(lat));ds.createDimension('lon',len(lon));ds.createDimension('nv',2)
    for name,vals,unit,axis in [('lat',lat,'degrees_north','Y'),('lon',lon,'degrees_east','X')]:
        v=ds.createVariable(name,'f8',(name,));v[:]=vals;v.units=unit;v.axis=axis
        v.standard_name='latitude' if name=='lat' else 'longitude';v.bounds=name+'_bounds'
        delta=abs(vals[1]-vals[0])/2
        bounds=np.column_stack([vals+delta,vals-delta]) if vals[0]>vals[-1] else np.column_stack([vals-delta,vals+delta])
        ds.createVariable(v.bounds,'f8',(name,'nv'))[:]=bounds
    crs=ds.createVariable('crs','i4');crs.assignValue(0);crs.grid_mapping_name='latitude_longitude';crs.epsg_code='EPSG:4326'
    crs.semi_major_axis=6378137.;crs.inverse_flattening=298.257223563
    ds.Conventions='CF-1.8';ds.run_signature=signature;ds.statistic=kind;ds.complete=0
    ds.model='Sentinel-3 OLCI Ensemble Hyper-MoE-VAE V2 Corrected, individual targets'
    ds.development_pool=8510;ds.ensemble_members=10;ds.latent_draws_per_member=12
    ds.feature_order=json.dumps(FEATURES);ds.retrieval_plan=json.dumps(PLAN)
    ds.pixel_policy='Existing mosaic model_eligible=1; 21 finite inputs; nine nonnegative Rrs; no gap fill or range exclusion'
    ds.uncertainty='P50 only; no calibrated uncertainty intervals';ds.grid_note='1/90 degree; nominal 1.2 km at equator, not equal-area'
    ds.range_note='Outside any full-development-pool feature min/max: diagnostic only, not a calibrated OOD test'
    ds.coastal_note='Original mosaics do not contain an independent target-grid land/water mask; mixed shoreline pixels may remain'
    opts=tile_options(lat,lon)
    for t in TARGETS:
        v=ds.createVariable(t+'_P50','f4',('lat','lon'),fill_value=NODATA,**opts)
        v.units=UNITS[t];v.grid_mapping='crs';v.long_name=f'{t} concentration, {kind}'
        if kind=='monthly_median_of_daily_P50':
            v=ds.createVariable(t+'_valid_days','u1',('lat','lon'),fill_value=FLAG_FILL,**opts)
            v.units='days';v.grid_mapping='crs';v.long_name='Number of valid daily P50 values'
    if kind=='daily_P50':
        for name in ['outside_development_range','near_zero_denominator']:
            v=ds.createVariable(name,'u1',('lat','lon'),fill_value=FLAG_FILL,**opts)
            v.flag_values=np.array([0,1],np.uint8);v.flag_meanings='false true';v.grid_mapping='crs'
    else:
        for name in ['outside_development_range_days','near_zero_denominator_days']:
            v=ds.createVariable(name,'u1',('lat','lon'),fill_value=FLAG_FILL,**opts);v.units='days';v.grid_mapping='crs'


def completed(path,signature,lat,lon,kind):
    if not path.exists():return False
    with nc_dataset(path,'r') as ds:
        required=[t+'_P50' for t in TARGETS]
        if kind=='daily_P50':required+=['outside_development_range','near_zero_denominator']
        else:required += [t+'_valid_days' for t in TARGETS]+['outside_development_range_days','near_zero_denominator_days']
        if (getattr(ds,'run_signature','')!=signature or int(getattr(ds,'complete',0))!=1 or getattr(ds,'statistic','')!=kind
            or not np.array_equal(np.asarray(ds['lat'][:]),lat) or not np.array_equal(np.asarray(ds['lon'][:]),lon)
            or any(v not in ds.variables for v in required)):
            raise RuntimeError(f'Incompatible/incomplete existing output: {path}')
    return True


def tile_read(src,sl):
    mask=read_flag(src['model_eligible'],sl)==1
    if not mask.any():return mask,None,None
    x=np.column_stack([read_float(src[name],sl)[mask] for name in FEATURES])
    if not np.isfinite(x).all() or (x[:,:9]<0).any():raise ValueError('Mosaic eligibility mask contradicts stored features')
    if not (read_flag(src['valid_21_features'],sl)[mask]==1).all():raise ValueError('Invalid feature mask')
    near=read_flag(src['near_zero_denominator'],sl)[mask]
    if not np.isin(near,[0,1]).all():raise ValueError('Unexpected near-zero mask')
    return mask,x,near


def write_day(path,source,d,lat,lon,ensembles,signature,source_info):
    if completed(path,signature,lat,lon,'daily_P50'):
        with nc_dataset(path) as ds:qc=json.loads(ds.daily_qc)
        print(f'{d}: reusing verified daily prediction',flush=True);return qc
    tmp=path.with_suffix('.partial.nc');tmp.unlink(missing_ok=True)
    start=time.perf_counter();n=ood_n=near_n=0
    tmin={t:float('inf') for t in TARGETS};tmax={t:float('-inf') for t in TARGETS}
    outside_targets={t:0 for t in TARGETS}
    label_min={t:float(YTR[MTR[:,j],j].min()) for j,t in enumerate(TARGETS)}
    label_max={t:float(YTR[MTR[:,j],j].max()) for j,t in enumerate(TARGETS)}
    print(f'\n{d}: daily inference | {free_space():.1f} GB free',flush=True)
    with nc_dataset(source,'r') as src,nc_dataset(tmp,'w',format='NETCDF4') as dst:
        # Recheck the file has not changed since preflight.
        st=source.stat()
        if st.st_size!=source_info['bytes'] or st.st_mtime_ns!=source_info['mtime_ns'] or str(src.run_signature)!=source_info['mosaic_signature']:
            raise RuntimeError('Mosaic changed after preflight')
        create_grid(dst,lat,lon,'daily_P50',signature)
        dst.date=d.isoformat();dst.source_file=str(source);dst.source_mosaic_signature=str(src.run_signature)
        dst.time_coverage_start=d.isoformat()+'T00:00:00Z';dst.time_coverage_end=(d+timedelta(days=1)).isoformat()+'T00:00:00Z';dst.time_end_exclusive='true'
        # Limit HDF5 chunk caches to avoid holding dozens of large arrays.
        for name in FEATURES+['model_eligible','valid_21_features','near_zero_denominator']:
            src[name].set_var_chunk_cache(1024**2,1009,.75)
        for r0 in range(0,len(lat),TILE_ROWS):
            r1=min(r0+TILE_ROWS,len(lat))
            # Read one full latitude strip of eligibility once; skip empty tiles.
            rowmask=read_flag(src['model_eligible'],np.s_[r0:r1,:])==1
            for c0 in range(0,len(lon),TILE_COLS):
                c1=min(c0+TILE_COLS,len(lon));sl=np.s_[r0:r1,c0:c1]
                if not rowmask[:,c0:c1].any():continue
                mask,x,near=tile_read(src,sl)
                if x is None:raise RuntimeError('Eligibility changed within read')
                ood=((x<RANGE_LO)|(x>RANGE_HI)).any(axis=1)
                n+=len(x);ood_n+=int(ood.sum());near_n+=int(near.sum())
                flags=np.full(mask.shape,FLAG_FILL,np.uint8);flags[mask]=ood.astype(np.uint8);dst['outside_development_range'][sl]=flags
                flags[mask]=near;dst['near_zero_denominator'][sl]=flags
                result={t:np.empty(len(x),np.float32) for t in TARGETS}
                for j in range(0,len(x),PRED_BATCH):
                    end=min(j+PRED_BATCH,len(x))
                    pred=predict_batch(x[j:end],ensembles,(d.isoformat(),r0,c0,j))
                    for t in TARGETS:result[t][j:end]=pred[t]
                for t in TARGETS:
                    v=result[t];a=np.full(mask.shape,NODATA,np.float32);a[mask]=v;dst[t+'_P50'][sl]=a
                    tmin[t]=min(tmin[t],float(v.min()));tmax[t]=max(tmax[t],float(v.max()))
                    outside_targets[t]+=int(((v<label_min[t])|(v>label_max[t])).sum())
                del x,near,ood,result,flags,a,pred
            if r0%(TILE_ROWS*8)==0 or r1==len(lat):
                elapsed=time.perf_counter()-start
                print(f'  rows {r1:,}/{len(lat):,} | predicted {n:,} | {elapsed/60:.1f} min elapsed',flush=True)
                dst.sync();free_space()
        if n!=source_info['eligible_cells']:raise ValueError(f'Predicted {n}, expected {source_info["eligible_cells"]} from mosaic QC')
        if not n:raise ValueError('No predicted pixels')
        qc=dict(date=d.isoformat(),source=source.name,eligible_pixels=n,predicted_pixels=n,grid_pixels=len(lat)*len(lon),
                outside_development_range=ood_n,outside_development_range_pct=100*ood_n/n,
                near_zero_denominator=near_n,elapsed_seconds=time.perf_counter()-start)
        for t in TARGETS:
            qc[t+'_min']=tmin[t];qc[t+'_max']=tmax[t];qc[t+'_outside_label_range']=outside_targets[t]
        dst.daily_qc=json.dumps(qc,allow_nan=False);dst.complete=1;dst.sync()
    if not completed(tmp,signature,lat,lon,'daily_P50'):raise RuntimeError('Daily readback failed')
    os.replace(tmp,path)
    print(f'{d}: saved {path.name} | {path.stat().st_size/1e9:.3f} GB | {n:,} pixels',flush=True)
    return qc

# ===== MONTHLY MEDIAN OF THE DAILY P50 CONCENTRATIONS =====
def median_block(z,min_days):
    count=np.isfinite(z).sum(axis=0,dtype=np.uint8)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='All-NaN slice encountered',category=RuntimeWarning)
        med=np.nanmedian(z,axis=0,overwrite_input=True).astype(np.float32)
    med[(count<min_days)|~np.isfinite(med)]=NODATA
    return med,count


def aggregate_month(path,daily,lat,lon,signature):
    if completed(path,signature,lat,lon,'monthly_median_of_daily_P50'):
        print('Monthly median already complete',flush=True);return
    tmp=path.with_suffix('.partial.nc');tmp.unlink(missing_ok=True)
    with ExitStack() as stack:
        sources=[stack.enter_context(nc_dataset(p,'r')) for p in daily]
        dst=stack.enter_context(nc_dataset(tmp,'w',format='NETCDF4'))
        create_grid(dst,lat,lon,'monthly_median_of_daily_P50',signature)
        dst.time_coverage_start=START.isoformat()+'T00:00:00Z';dst.time_coverage_end=(END+timedelta(days=1)).isoformat()+'T00:00:00Z';dst.time_end_exclusive='true'
        dst.minimum_valid_days=MIN_VALID_DAYS;dst.daily_files=json.dumps([p.name for p in daily])
        dst.temporal_method='Unweighted pixelwise median of available daily concentration P50 in original concentration units; missing days ignored'
        for s in sources:
            for name in [t+'_P50' for t in TARGETS]+['outside_development_range','near_zero_denominator']:
                s[name].set_var_chunk_cache(512*1024,1009,.75)
        stats={t:dict(valid_cells=0,one_day_cells=0,valid_day_sum=0) for t in TARGETS}
        for r0 in range(0,len(lat),TILE_ROWS):
            r1=min(r0+TILE_ROWS,len(lat))
            for c0 in range(0,len(lon),TILE_COLS):
                c1=min(c0+TILE_COLS,len(lon));sl=np.s_[r0:r1,c0:c1]
                # The common daily valid mask is encoded by diagnostic flags (0 or 1).
                of=np.stack([read_flag(s['outside_development_range'],sl) for s in sources])
                valid=(of!=FLAG_FILL);count=valid.sum(axis=0,dtype=np.uint8)
                if not count.any():
                    # Explicit zeros across entirely unobserved tiles, not missing count data.
                    for name in [t+'_valid_days' for t in TARGETS]+['outside_development_range_days','near_zero_denominator_days']:
                        dst[name][sl]=count
                    continue
                near=np.stack([read_flag(s['near_zero_denominator'],sl) for s in sources])
                if not np.array_equal(near!=FLAG_FILL,valid):raise ValueError('Daily diagnostic masks differ')
                dst['outside_development_range_days'][sl]=(of==1).sum(axis=0,dtype=np.uint8)
                dst['near_zero_denominator_days'][sl]=(near==1).sum(axis=0,dtype=np.uint8)
                for t in TARGETS:
                    z=np.stack([read_float(s[t+'_P50'],sl) for s in sources])
                    if not np.array_equal(np.isfinite(z),valid):raise ValueError('Daily prediction mask differs from QC')
                    med,n=median_block(z,MIN_VALID_DAYS)
                    dst[t+'_P50'][sl]=med;dst[t+'_valid_days'][sl]=n
                    stats[t]['valid_cells']+=int((n>=MIN_VALID_DAYS).sum());stats[t]['one_day_cells']+=int((n==1).sum());stats[t]['valid_day_sum']+=int(n.sum(dtype=np.int64))
            if r0%(TILE_ROWS*16)==0 or r1==len(lat):
                print(f'Monthly median: rows {r1:,}/{len(lat):,}',flush=True);dst.sync();free_space()
        dst.monthly_qc=json.dumps(stats);dst.complete=1;dst.sync()
    if not completed(tmp,signature,lat,lon,'monthly_median_of_daily_P50'):raise RuntimeError('Monthly readback failed')
    os.replace(tmp,path)
    write_json(QC_DIR/'Monthly_QC.json',stats)


def export_monthly_geotiffs(monthly):
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.windows import Window
    folder=DEST/'Monthly_GeoTIFF';folder.mkdir(exist_ok=True)
    with nc_dataset(monthly,'r') as ds:
        if int(ds.complete)!=1 or ds.statistic!='monthly_median_of_daily_P50':raise ValueError('Not a completed monthly file')
        lat=np.asarray(ds['lat'][:]);lon=np.asarray(ds['lon'][:]);h,w=len(lat),len(lon)
        dx=abs(lon[1]-lon[0]);dy=abs(lat[1]-lat[0]);transform=from_origin(lon.min()-dx/2,lat.max()+dy/2,dx,dy)
        # Grid was audited as north-to-south latitude and west-to-east longitude.
        names=[t+s for t in TARGETS for s in ('_P50','_valid_days')]+['outside_development_range_days','near_zero_denominator_days']
        for name in names:
            is_count=not name.endswith('_P50');p=folder/f'{monthly.stem}_{name}.tif'
            if p.exists():
                with rasterio.open(p) as f:
                    if f.tags().get('source_signature')!=ds.run_signature or f.shape!=(h,w) or f.transform!=transform:raise RuntimeError(f'Incompatible GeoTIFF: {p}')
                continue
            tmp=p.with_name(p.stem+'.partial.tif')
            with rasterio.open(tmp,'w',driver='GTiff',height=h,width=w,count=1,crs='EPSG:4326',transform=transform,
                dtype='uint8' if is_count else 'float32',nodata=255 if is_count else float(NODATA),compress='deflate',tiled=True,
                blockxsize=256,blockysize=256,BIGTIFF='IF_SAFER') as f:
                f.update_tags(source_signature=ds.run_signature,units=ds[name].units)
                for r0 in range(0,h,256):
                    r1=min(r0+256,h);sl=np.s_[r0:r1,:]
                    a=read_flag(ds[name],sl) if is_count else np.ma.asarray(ds[name][sl],dtype=np.float32).filled(NODATA)
                    f.write(a,1,window=Window(0,r0,w,r1-r0))
            os.replace(tmp,p);free_space();print(f'Saved {p.name}',flush=True)


def run_global():
    import netCDF4
    if EXPORT_MONTHLY_TIFFS:import rasterio
    if not 1<=MIN_VALID_DAYS<=30:raise ValueError('MIN_VALID_DAYS must be 1–30')
    print(f'Device: {DEVICE} | prediction batch: {PRED_BATCH} | 120 draws per target/pixel',flush=True)
    if DEVICE.type=='cpu':warnings.warn('CPU inference will be very expensive at 1.2 km. Use a working CUDA GPU if available.')
    cfg=load_hpo();full,counts,train_identity=load_development(cfg)
    self_test(cfg)
    paths,(lat,lon),records=preflight()  # ALL 30 headers before training
    OUT.mkdir(parents=True,exist_ok=True);print(f'Free disk: {free_space():.2f} GB',flush=True)
    ensembles,hashes=train_deployment(full,counts,cfg,train_identity)
    # Same daily signature regardless of first-day pilot or full month selection.
    identity=dict(version=VERSION,train_identity=fingerprint(train_identity),checkpoint_sha256=hashes,
                  sources=records,plan=PLAN,features=FEATURES,draws=MC_DRAWS_PER_MEMBER,
                  tile=[TILE_ROWS,TILE_COLS],batch=PRED_BATCH,device=str(DEVICE),torch=str(torch.__version__),numpy=np.__version__,
                  min_valid_days=MIN_VALID_DAYS)
    identity_guard(DEST,identity);sig=fingerprint(identity)
    DAILY_DIR.mkdir(exist_ok=True);QC_DIR.mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(QC_DIR/'Global_Sentinel3_Input_Audit.csv',index=False)
    # Benchmark a real representative valid tile BEFORE the full daily inference.
    # This is a throughput diagnostic only, not a scientific validation.
    with nc_dataset(paths[START],'r') as ds:
        found=False
        for r0 in range(0,NY,TILE_ROWS):
            rowmask=read_flag(ds['model_eligible'],np.s_[r0:min(r0+TILE_ROWS,NY),:])==1
            for c0 in range(0,NX,TILE_COLS):
                if not rowmask[:,c0:c0+TILE_COLS].any():continue
                _,x,_=tile_read(ds,np.s_[r0:min(r0+TILE_ROWS,NY),c0:min(c0+TILE_COLS,NX)])
                if len(x)<min(128,PRED_BATCH):continue
                x=x[:PRED_BATCH];predict_batch(x,ensembles,'warmup')
                if DEVICE.type=='cuda':torch.cuda.synchronize()
                tic=time.perf_counter();predict_batch(x,ensembles,'benchmark')
                if DEVICE.type=='cuda':torch.cuda.synchronize()
                sec=time.perf_counter()-tic;rate=len(x)/max(sec,1e-9)
                print(f'Real-pixel inference benchmark: {rate:,.0f} pixels/s (all 3 targets); excludes full I/O.',flush=True)
                write_json(QC_DIR/'Inference_Benchmark.json',dict(pixels=len(x),seconds=sec,pixels_per_second=rate,device=str(DEVICE)))
                found=True;break
            if found:break
    if not found:raise RuntimeError('No tile with enough valid pixels for throughput benchmark')
    if BENCHMARK_ONLY:
        print('Benchmark-only run complete; no daily prediction rasters generated.',flush=True)
        return QC_DIR/'Inference_Benchmark.json'
    days=list(paths);requested=days[:1] if FIRST_DAY_ONLY else days
    daily=[];qcrows=[]
    # Existing completed days are read back and recorded in the cumulative QC.
    for d,record in zip(days,records):
        daypath=DAILY_DIR/f'S3AB_HMOE_P50_{d:%Y%m%d}.nc'
        if d in requested:
            qc=write_day(daypath,paths[d],d,lat,lon,ensembles,sig,record)
            daily.append(daypath)
        elif completed(daypath,sig,lat,lon,'daily_P50'):
            with nc_dataset(daypath) as ds:qc=json.loads(ds.daily_qc)
        else:continue
        qc['output_bytes']=daypath.stat().st_size
        qcrows.append(qc);write_json(QC_DIR/f'Daily_QC_{d:%Y%m%d}.json',qc)
        qpath=QC_DIR/'Daily_Prediction_QC.csv';qtmp=qpath.with_suffix('.tmp')
        pd.DataFrame(qcrows).to_csv(qtmp,index=False);os.replace(qtmp,qpath)
        print(f'Completed {len(qcrows)}/30 days',flush=True)
    if FIRST_DAY_ONLY:
        print(f'April 1 pilot complete: {daily[0]}\nSet FIRST_DAY_ONLY=False and rerun to reuse checkpoints and April 1.',flush=True)
        return daily[0]
    if len(daily)!=30:raise RuntimeError('All 30 completed daily predictions required')
    monthly=DEST/'S3AB_HMOE_Median_20260401_20260430.nc'
    aggregate_month(monthly,daily,lat,lon,sig)
    # Also restore QC when monthly was already complete.
    with nc_dataset(monthly) as ds:write_json(QC_DIR/'Monthly_QC.json',json.loads(ds.monthly_qc))
    if EXPORT_MONTHLY_TIFFS:export_monthly_geotiffs(monthly)
    print('Completed monthly median:',monthly,flush=True);return monthly


# Execute only when running the script / Jupyter cell, not on import for tests.
if __name__=='__main__':
    output_file=run_global()
    print('Output:',output_file)
