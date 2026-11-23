# HyperSL V2 | single fine-tuned foundation model | split-conformal PI90
# Official encoder: https://github.com/kkweil/HyperSL (Kong et al., 2025).
# Adaptation references: HySens (10.1109/TGRS.2026.3691782), HyperEst (10.1016/j.jag.2025.104761).
# New gate, magnitude features and raw/log losses are hypotheses, NOT published HyperSL methods.
# No MDN and NO deep ensemble. Separate site-grouped split-conformal calibration for each outer partition.
# Kong et al. (2025), doi:10.1109/TGRS.2025.3566205
# Downstream regression adaptation, not a reproduction of pretraining.
# Install in your environment: pip install timm huggingface_hub optuna scikit-learn pandas numpy scipy
# Set QUICK_CHECK=True only for interface verification; use False for scientific results.
# For actual matched CV, change REFERENCE_FOLDS if the MDN CSV was moved.
# Reduced HPO budget, one pretrained HyperSL fine-tune per partition; scientifically held-out calibration.
# PyTorch + matching torchvision must already be installed.
from pathlib import Path
import os, sys, json, hashlib, random, copy, gc, importlib.util, urllib.request, re, warnings, math, inspect, contextlib, io
from collections import OrderedDict
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import r2_score
import optuna
from huggingface_hub import HfApi, hf_hub_download

TRAIN_CSV = Path(r'D:\PhD_Hyperspectral_WQData\Data\WQ_Final_master_Cleaned_Merged\01_TRAIN_6811_Final.csv')
TEST_CSV = Path(r'D:\PhD_Hyperspectral_WQData\Data\WQ_Final_master_Cleaned_Merged\02_TEST_1700_Final.csv')
ROOT = Path(r'D:\PhD_Hyperspectral_WQData\All_Model_results\Hyper_SL_V2')
# Full experiment is the default. QUICK_CHECK is a deliberately tiny non-scientific run.
QUICK_CHECK = False
OUT = ROOT / ('Quick_Check_Single_Finetune_PI90' if QUICK_CHECK else 'Single_Finetune_PI90')
ASSETS = ROOT / 'Official_Assets'
V1_ASSETS = ROOT.parent / 'Hyper_SL' / 'Official_Assets'
LOCAL_CHECKPOINT = None  # optional verified manually downloaded official checkpoint
HF_FILENAME = None  # exact HF name if needed
ALLOW_TRUSTED_LEGACY_PICKLE = False
# Reuse exact MDN folds when available. Set explicit path if stored elsewhere.
REFERENCE_FOLDS = ROOT.parent / 'MDN_V6' / '5Fold' / 'SiteGrouped_Fold_Assignments.csv'
REQUIRE_REFERENCE_FOLDS = True  # fail rather than silently change the benchmark folds
RUN_5FOLD, RUN_LORO, RUN_TEST = True, not QUICK_CHECK, not QUICK_CHECK
RUN_OCCLUSION = False  # disabled to avoid costly extra inference
RUN_PRETRAIN_ABLATION = False  # disabled in the streamlined foundation-model benchmark
SEEDS = [42]  # ONE model trained per CV fold, LORO region, or independent-test partition
MAX_EPOCHS = 8 if QUICK_CHECK else 90
PATIENCE = 3 if QUICK_CHECK else 12
WARMUP = 2 if QUICK_CHECK else 6
N_TRIALS = 2 if QUICK_CHECK else 6  # compact nested HPO; increase for extensive publication tuning
INNER_FOLDS = 1 if QUICK_CHECK else 2
BATCH = 32 if torch.cuda.is_available() else 16
PRED_BATCH = 64 if torch.cuda.is_available() else 32
BASE_SEED = 42
TARGETS = ['Chla','TSS','aCDOM440']
ALPHA = 0.10  # per-target marginal 90% split-conformal intervals in log10 concentration
CAL_SPLITS = 6  # grouped ~1/6 calibration; never used for HPO/fit/early stopping
MIN_CAL_LABELS = 25
EXPS = {'Individual_Chla':[0], 'Individual_TSS':[1], 'Individual_aCDOM440':[2], 'Joint_PartialLabels':[0,1,2]}
# Contiguous windows only; preserve physical band order and actual wavelengths.
# No spectral region is assumed useless. Full window is a forced reference in HPO.
WINDOWS = {'Individual_Chla': {'full':(0,9999),'trim_blue':(420,9999)},
           'Individual_TSS': {'full':(0,9999),'trim_blue':(420,9999)},
           'Individual_aCDOM440': {'full':(0,9999),'trim_red':(0,650)},
           'Joint_PartialLabels': {'full':(0,9999),'trim_edge':(410,9999)}}
VERSION = 'HyperSL_V2_single_finetune_splitconformal_20261117_v1'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(min(6,max(1,(os.cpu_count() or 2)//2)))
optuna.logging.set_verbosity(optuna.logging.WARNING)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def save_json(p,d):
    p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(d,indent=2,default=str),encoding='utf-8')

def cpu_state(m): return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}

# ===== Official assets: download only official source, pin commit + weight revision =====
def setup_official():
    ASSETS.mkdir(parents=True,exist_ok=True)
    source=ASSETS/'official_model.py'; manifest=ASSETS/'source_revision.json'
    if not source.exists() and (V1_ASSETS/'official_model.py').exists() and (V1_ASSETS/'source_revision.json').exists():
        old=json.loads((V1_ASSETS/'source_revision.json').read_text())
        if sha(V1_ASSETS/'official_model.py')!=old['sha256']: raise RuntimeError('V1 official source hash mismatch')
        source.write_bytes((V1_ASSETS/'official_model.py').read_bytes()); save_json(manifest,old)
    if not source.exists():
        req=urllib.request.Request('https://api.github.com/repos/kkweil/HyperSL/commits/main',headers={'User-Agent':'HyperSL-PACE-research'})
        with urllib.request.urlopen(req,timeout=60) as f: rev=json.load(f)['sha']
        url=f'https://raw.githubusercontent.com/kkweil/HyperSL/{rev}/engine/model.py'
        with urllib.request.urlopen(url,timeout=60) as f: payload=f.read()
        source.write_bytes(payload); save_json(manifest,{'commit':rev,'url':url,'sha256':sha(source)})
    if not manifest.exists(): raise RuntimeError('Source revision manifest missing; restore official assets or remove the cached source and rerun.')
    source_info=json.loads(manifest.read_text())
    if sha(source)!=source_info['sha256']: raise RuntimeError('Official source hash changed.')
    spec=importlib.util.spec_from_file_location('hypersl_official_model',source)
    mod=importlib.util.module_from_spec(spec); sys.modules[spec.name]=mod; spec.loader.exec_module(mod)
    enc_cls=mod.SpectralSharedEncoder
    if LOCAL_CHECKPOINT is not None:
        candidates=[(Path(LOCAL_CHECKPOINT),'manual official release')]
    elif HF_FILENAME is None and (V1_ASSETS/'Verified_Checkpoint.json').exists() and Path(json.loads((V1_ASSETS/'Verified_Checkpoint.json').read_text())['checkpoint']).is_file():
        old=json.loads((V1_ASSETS/'Verified_Checkpoint.json').read_text()); op=Path(old['checkpoint'])
        if sha(op)!=old['checkpoint_sha256']: raise RuntimeError('V1 checkpoint hash mismatch')
        candidates=[(op,old['checkpoint_reference'])]
    else:
        api=HfApi(); info=api.model_info('WeilKon/HyperSL'); rev=info.sha
        files=[s.rfilename for s in info.siblings if s.rfilename.lower().endswith(('.pt','.pth','.ckpt','.bin'))]
        if HF_FILENAME is not None:
            if HF_FILENAME not in files: raise RuntimeError(f'Checkpoint not found; available files: {files}')
            files=[HF_FILENAME]
        else:
            # Prefer the released 95%-mask checkpoint; validate ALL architecture keys below.
            files=sorted(files,key=lambda s: ('mask95' not in s.lower(), '10_' not in Path(s).name, s))
        if not files: raise RuntimeError('No checkpoint files listed; download official weights and set LOCAL_CHECKPOINT.')
        print('Official checkpoint candidates:',files,flush=True)
        candidates=((Path(hf_hub_download('WeilKon/HyperSL',filename=f,revision=rev,cache_dir=str(ASSETS/'hf_cache'))),f'{rev}:{f}') for f in files)
    errors=[]
    for path,ref in candidates:
        try:
            ck=torch.load(path,map_location='cpu',weights_only=not ALLOW_TRUSTED_LEGACY_PICKLE)
            sd=ck.get('model',ck.get('state_dict',ck))
            if not isinstance(sd,dict): raise ValueError('Checkpoint is not a state dictionary')
            sd={k.removeprefix('module.').removeprefix('spectral_encoder.'):v for k,v in sd.items()}
            # Published small configuration: actual release can have misleading "base" filename.
            if tuple(sd['global_token'].shape)!=(1,1,256): raise ValueError('Not the official 256-dimensional small encoder')
            with contextlib.redirect_stdout(io.StringIO()):
                model=enc_cls(embedding_dim=256,encoder_depth=8,decoder_depth=4,num_heads=8)
            model.load_state_dict(sd,strict=True)  # no missing, mismatched, or random encoder weights
            del ck, sd
            model.eval()
            with torch.no_grad():
                x=torch.linspace(.01,.8,127).reshape(1,1,127).repeat(2,1,1)
                w=torch.linspace(400.,699.,127).repeat(2,1)
                z=model.encoder_forward(x,w,0.)[0]
                z2=model.encoder_forward(x,w,0.)[0]
                # Official zero-mask code still permutes tokens; outputs should be nearly invariant.
                invariance=float((z-z2).abs().max())
                if not torch.allclose(z,z2,rtol=1e-4,atol=1e-4):
                    raise RuntimeError(f'Zero-mask repeatability check failed: {invariance}')
            if z.shape!=(2,1,256) or not torch.isfinite(z).all(): raise RuntimeError(f'Unexpected official encoder output: {z.shape}')
            state=cpu_state(model); del model
            meta={'source':source_info,'checkpoint':str(path),'checkpoint_reference':ref,'checkpoint_sha256':sha(path),
                  'embedding_dim':256,'encoder_depth':8,'decoder_depth':4,'heads':8,'strict_load':True,'zero_mask_repeat_max_abs':invariance}
            save_json(ASSETS/'Verified_Checkpoint.json',meta)
            print('Verified official HyperSL checkpoint:',ref,flush=True)
            return enc_cls,state,meta
        except Exception as e:
            errors.append(f'{ref}: {type(e).__name__}: {e}')
            print('Rejected checkpoint:',errors[-1],flush=True)
    raise RuntimeError('No compatible official small checkpoint. Do not train from random initialization.\n'+'\n'.join(errors))

# ===== Data checks and grouping (same union strategy as MDN V6) =====
def read_data(p):
    df=pd.read_csv(p,low_memory=False,dtype={'ID':str,'Region_ID':str}).reset_index(drop=True)
    required=['ID','Dataset_ID','Site_name','Latitude','Longitude','Region_ID']+TARGETS
    if set(required)-set(df): raise ValueError(f'Missing columns: {set(required)-set(df)}')
    if df.ID.isna().any() or df.ID.astype(str).duplicated().any() or df.Region_ID.isna().any(): raise ValueError('Invalid IDs or regions')
    cols=sorted([c for c in df if c.startswith('PACE_Rrs_')],key=lambda c:float(c.split('PACE_Rrs_')[1]))
    waves=np.array([float(c.split('PACE_Rrs_')[1]) for c in cols],dtype=np.float32)
    if len(cols)!=127 or not (np.diff(waves)>0).all() or waves.min()<395 or waves.max()>705: raise ValueError('Expected 127 ordered wavelengths in nm')
    X=df[cols].apply(pd.to_numeric,errors='coerce').to_numpy(np.float64)
    if not np.isfinite(X).all() or (X<0).any(): raise ValueError('Nonfinite or negative Rrs: audit QC rather than silently dropping samples')
    h=pd.util.hash_pandas_object(pd.DataFrame(X,columns=cols).round(12),index=False).to_numpy()
    y=df[TARGETS].apply(pd.to_numeric,errors='coerce').to_numpy(float); m=np.isfinite(y)&(y>0)
    for j,t in enumerate(TARGETS):
        if 'Has_'+t in df:
            f=pd.to_numeric(df['Has_'+t],errors='coerce').fillna(0).to_numpy()==1
            if np.any(f&~m[:,j]): raise ValueError('Invalid positive label flag '+t)
            m[:,j]&=f
    return df,cols,waves,X.astype(np.float32),np.where(m,y,np.nan),m,h

def groups_for(df,h):
    p=list(range(len(df))); first={}; bad={'','nan','none','unknown','n/a','na','0'}
    def find(i):
        while p[i]!=i: p[i]=p[p[i]]; i=p[i]
        return i
    lat=pd.to_numeric(df.Latitude,errors='coerce').to_numpy(); lon=pd.to_numeric(df.Longitude,errors='coerce').to_numpy()
    for i,(ds,site) in enumerate(zip(df.Dataset_ID,df.Site_name)):
        ds=str(ds).strip().casefold(); site=str(site).strip().casefold(); keys=[('rrs',int(h[i]))]
        if ds not in bad and site not in bad: keys.append(('site',ds,site))
        if np.isfinite(lat[i]) and np.isfinite(lon[i]) and abs(lat[i])<=90 and abs(lon[i])<=180 and (lat[i]!=0 or lon[i]!=0): keys.append(('coord',f'{lat[i]:.4f}',f'{lon[i]:.4f}'))
        for k in keys:
            if k in first:
                a,b=find(i),find(first[k]); p[b]=a
            else: first[k]=i
    return np.array([find(i) for i in range(len(df))])

# ===== Fold-only preprocessing =====
# A single fold-wide scaling factor retains spectral shape and magnitude; bandwise
# MinMax is the official preprocessing analogue. Shape-only is never used alone.
def magnitude_features(x, waves):
    x=np.asarray(x,dtype=np.float64); waves=np.asarray(waves,dtype=np.float64)
    integ=(np.trapezoid(x,x=waves,axis=1) if hasattr(np,'trapezoid') else np.trapz(x,x=waves,axis=1))/(waves[-1]-waves[0])
    a=np.column_stack([x.mean(1),x.max(1),x.min(1),x.std(1),integ])
    return np.log10(np.maximum(a,1e-8))

def fit_pp(X,Y,M,idx,js,waves,window,scaling,aux=False):
    low,high=window; sel=np.flatnonzero((waves>=low)&(waves<=high))
    if len(sel)<13 or not np.all(np.diff(sel)==1): raise ValueError('Invalid contiguous band window')
    x=X[idx][:,sel].astype(float)
    if scaling=='band_minmax': lo=x.min(0); hi=x.max(0)
    elif scaling=='robust_band': lo,hi=np.quantile(x,[.005,.995],axis=0)
    elif scaling=='global_scale': lo=np.zeros(len(sel)); hi=np.full(len(sel),np.quantile(x,.995))
    elif scaling=='log_global':
        xlog=np.log10(np.maximum(x,1e-8)); lo=np.full(len(sel),np.quantile(xlog,.005)); hi=np.full(len(sel),np.quantile(xlog,.995))
    else: raise ValueError(scaling)
    means=[]; scales=[]; raw=[]; bins=[]
    for j in js:
        v=Y[idx,j][M[idx,j]]
        if len(v)<20: raise ValueError('Too few labels in fitting subset')
        z=np.log10(v); means.append(z.mean()); scales.append(max(z.std(),1e-5)); raw.append(max(np.sqrt(np.mean(v*v)),1e-8)); bins.append(np.quantile(v,[.25,.5,.75]).tolist())
    af=magnitude_features(x,waves[sel]); qlo,qhi=np.quantile(x,[.005,.995],axis=0)
    return {'indices':sel.tolist(),'wavelengths':waves[sel].tolist(),'lo':lo.tolist(),'span':np.maximum(hi-lo,1e-8).tolist(),
            'scaling':scaling,'aux':bool(aux),'aux_mean':af.mean(0).tolist(),'aux_std':np.maximum(af.std(0),1e-5).tolist(),
            'log_mean':means,'log_std':scales,'raw_rms':raw,'concentration_bins':bins,'targets':[TARGETS[j] for j in js],
            'raw_median':np.median(x,axis=0).tolist(),'raw_q005':qlo.tolist(),'raw_q995':qhi.tolist()}

def transform(X,pp):
    raw=X[:,pp['indices']].astype(np.float64)
    x=np.log10(np.maximum(raw,1e-8)) if pp['scaling']=='log_global' else raw
    x=((x-np.asarray(pp['lo']))/np.asarray(pp['span'])).astype(np.float32)
    # Do not clip held-out data: report support excursions separately.
    if pp['aux']:
        a=(magnitude_features(raw,pp['wavelengths'])-np.asarray(pp['aux_mean']))/np.asarray(pp['aux_std'])
        x=np.concatenate([x,a.astype(np.float32)],axis=1)
    if not np.isfinite(x).all(): raise FloatingPointError('Nonfinite transformed input')
    return x

def tensor_data(X,Y,M,idx,js,pp):
    x=transform(X[idx],pp); mask=M[idx][:,js]; y=Y[idx][:,js]
    z=np.where(mask,(np.log10(np.where(mask,y,1))-np.array(pp['log_mean']))/np.array(pp['log_std']),0).astype(np.float32)
    return torch.from_numpy(x),torch.from_numpy(z),torch.from_numpy(mask)

# ===== Unchanged original encoder; optional bounded smooth wavelength gate =====
class HyperSLRegressor(nn.Module):
    def __init__(self,enc_cls,pretrained,d,hp,pp):
        super().__init__()
        with contextlib.redirect_stdout(io.StringIO()):
            self.encoder=enc_cls(embedding_dim=256,encoder_depth=8,decoder_depth=4,num_heads=8)
        if pretrained is not None: self.encoder.load_state_dict(pretrained,strict=True)
        self.hp=dict(hp); self.aux=int(pp['aux'])*5; self.band_count=len(pp['wavelengths'])
        self.register_buffer('waves',torch.tensor(pp['wavelengths'],dtype=torch.float32))
        # Linear interpolation in physical wavelength space, not band index.
        w=np.asarray(pp['wavelengths'],dtype=float); knots=np.linspace(w.min(),w.max(),12)
        basis=np.column_stack([np.interp(w,knots,np.eye(len(knots))[j]) for j in range(len(knots))])
        self.register_buffer('gate_basis',torch.tensor(basis,dtype=torch.float32))
        self.gate_logits=nn.Parameter(torch.zeros(len(knots)),requires_grad=False)
        hidden=hp['hidden']; layers=[nn.LayerNorm(256),nn.Linear(256,hidden),nn.GELU(),nn.Dropout(hp['dropout'])]
        # Normalize embedding only: magnitude features bypass LayerNorm and the gate.
        self.feature_head=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.Linear(hidden+self.aux,hidden),nn.GELU(),nn.Dropout(hp['dropout']),nn.Linear(hidden,d))
        self.set_trainable(False)
    def gate_weights(self):
        # Identity at initialization; constrained to (0.1,1.9): attenuate, never delete.
        if not self.hp['gate']: return torch.ones_like(self.waves)
        return 1.+.9*torch.tanh(self.gate_basis@self.gate_logits)
    def regularizer(self):
        w=self.gate_weights()
        return (w-1).square().mean()+4.*(w[1:]-w[:-1]).square().mean()
    def set_trainable(self,adapt):
        self.adapt=bool(adapt); self.n=self.hp['unfreeze'] if adapt else 0
        self.tokenizer=bool(adapt and self.hp['tokenizer']); self.gate_active=bool(adapt and self.hp['gate'])
        for p in self.encoder.parameters(): p.requires_grad=False
        if self.n:
            for p in self.encoder.transformer_encoder_layer.parameters(): p.requires_grad=True
            if self.n>1:
                for block in list(self.encoder.encoder_blocks)[-(self.n-1):]:
                    for p in block.parameters(): p.requires_grad=True
            if self.n==8: self.encoder.global_token.requires_grad=True
        if self.tokenizer:
            for i in range(1,5):
                for p in getattr(self.encoder,f'embedding_layer_{i}').parameters(): p.requires_grad=True
        self.gate_logits.requires_grad_(self.gate_active)
    def train(self,mode=True):
        super().train(mode); self.encoder.eval()
        if mode and self.n:
            self.encoder.transformer_encoder_layer.train()
            if self.n>1:
                for block in list(self.encoder.encoder_blocks)[-(self.n-1):]: block.train()
        if mode and self.tokenizer:
            for i in range(1,5): getattr(self.encoder,f'embedding_layer_{i}').train()
        return self
    def cacheable(self): return not (self.n or self.tokenizer or self.gate_active)
    def embedding(self,x):
        raw=x[:,:self.band_count]; extra=x[:,self.band_count:]
        w=self.waves.unsqueeze(0).expand(x.size(0),-1)
        # Do not touch the official tokenizer, positional encoding, attention or pooling.
        weighted=raw*self.gate_weights()
        z=self.encoder.encoder_forward(weighted.unsqueeze(1),w,0.)[0].squeeze(1)
        return torch.cat([z,extra],dim=1)
    def from_features(self,z):
        return self.head(torch.cat([self.feature_head(z[:,:256]),z[:,256:]],dim=1))
    def forward(self,x): return self.from_features(self.embedding(x))

# Task-balanced batch objective: dataset-level normalization gives equal target weight in expectation.
def masked_loss(p,z,m,mean,std,raw_scale,weights,kind):
    log_err=F.smooth_l1_loss(p,z,reduction='none',beta=.6) if kind!='log_mae' else (p-z).abs()
    if kind.startswith('log_'): err=log_err
    else:
        # Work in normalized raw space; fail on numerical overflow rather than clip predictions.
        unit_log=(p*std+mean-torch.log10(raw_scale))*math.log(10.)
        true_log=(z*std+mean-torch.log10(raw_scale))*math.log(10.)
        # Safely ignore missing labels BEFORE exponentiation, including their gradients.
        delta=torch.exp(torch.where(m,unit_log,0.))-torch.exp(torch.where(m,true_log,0.))
        raw_err=delta.square() if kind.endswith('mse') else F.smooth_l1_loss(delta,torch.zeros_like(delta),reduction='none',beta=.25)
        if kind.startswith('raw_'): err=raw_err
        else: err=.5*log_err+.5*raw_err
    return (torch.where(m,err,0.)*weights).sum(1).mean()

@torch.no_grad()
def predict_z(model,x,embedding=False):
    model.eval(); out=[]
    for a in x.split(PRED_BATCH):
        a=a.to(DEVICE); out.append((model.from_features(a) if embedding else model(a)).cpu().numpy())
    return np.concatenate(out)

@torch.no_grad()
def cache_features(model,x):
    model.set_trainable(False); model.eval()
    return torch.cat([model.embedding(a.to(DEVICE)).cpu() for a in x.split(PRED_BATCH)],0)

def raw_from_z(z,pp):
    log=z*np.asarray(pp['log_std'])+np.asarray(pp['log_mean'])
    if not np.isfinite(log).all() or np.max(np.abs(log))>30: raise FloatingPointError('Nonfinite/extreme log predictions; audit instead of clipping')
    return np.power(10.,log)

def score_val(p,y,m,pp):
    raw=raw_from_z(p,pp); scores=[]
    for j in range(y.shape[1]):
        g=m[:,j]
        if g.sum()<3: raise ValueError('Validation has insufficient target labels')
        lr=np.sqrt(np.mean((np.log10(raw[g,j])-np.log10(y[g,j]))**2))/pp['log_std'][j]
        rr=np.sqrt(np.mean((raw[g,j]-y[g,j])**2))/pp['raw_rms'][j]
        scores.append(.5*(lr+rr))
    return float(np.mean(scores))

# ===== Progressive tuning; fixed-clock cosine schedule identical in HPO and refit =====
def fit_model(ctx,idx,js,name,hp,seed,val=None,epochs=None,feat_cache=None,pretrained=True):
    seed_all(seed); X,Y,M=ctx['X'],ctx['Y'],ctx['M']; enc,state,waves=ctx['enc'],ctx['state'],ctx['waves']
    # For individual retrieval fit spectral statistics only on the actual supervised fitting rows.
    used=idx[M[idx][:,js].any(1)]
    pp=fit_pp(X,Y,M,used,js,waves,WINDOWS[name][hp['window']],hp['scaling'],hp['aux'])
    x,z,m=tensor_data(X,Y,M,used,js,pp)
    model=HyperSLRegressor(enc,state if pretrained else None,len(js),hp,pp).to(DEVICE)
    vx=None
    if val is not None: vx,_,_=tensor_data(X,Y,M,val,js,pp); vy=Y[val][:,js]; vm=M[val][:,js]
    key=hashlib.sha256((json.dumps(pp,sort_keys=True)+str(used.tolist())+str(val.tolist() if val is not None else None)).encode()).hexdigest()
    # Cache only deterministic frozen pretrained embeddings; random-init embeddings are seed-specific.
    if pretrained and feat_cache is not None and key in feat_cache: ex,ev=feat_cache[key]
    else:
        ex=cache_features(model,x); ev=cache_features(model,vx) if vx is not None else None
        if pretrained and feat_cache is not None:
            feat_cache[key]=(ex,ev)
            if len(feat_cache)>12: feat_cache.pop(next(iter(feat_cache)))
    # Create every eligible optimizer group before warmup; no scheduler group mismatch.
    model.set_trainable(True)
    enc_params=[p for n,p in model.encoder.named_parameters() if p.requires_grad and not n.startswith('embedding_layer_')]
    tok_params=[p for n,p in model.encoder.named_parameters() if p.requires_grad and n.startswith('embedding_layer_')]
    groups=[{'params':list(model.head.parameters())+list(model.feature_head.parameters()),'lr':hp['head_lr'],'base_lr':hp['head_lr'],'kind':'head'}]
    if enc_params: groups.append({'params':enc_params,'lr':hp['enc_lr'],'base_lr':hp['enc_lr'],'kind':'encoder'})
    if tok_params: groups.append({'params':tok_params,'lr':hp['enc_lr']*.3,'base_lr':hp['enc_lr']*.3,'kind':'tokenizer'})
    if hp['gate']: groups.append({'params':[model.gate_logits],'lr':hp['head_lr']*.5,'base_lr':hp['head_lr']*.5,'kind':'gate','weight_decay':0.})
    opt=torch.optim.AdamW(groups,weight_decay=hp['wd']); model.set_trainable(False)
    mu,sd,rs=[torch.tensor(pp[k],device=DEVICE,dtype=torch.float32) for k in ['log_mean','log_std','raw_rms']]
    wt=(len(m)/(len(js)*m.sum(0).float())).to(DEVICE)
    best=float('inf'); best_epoch=0; best_state=None; wait=0; hist=[]; duration=epochs or MAX_EPOCHS
    adapt=bool(hp['unfreeze'] or hp['tokenizer'] or hp['gate'])
    for ep in range(1,duration+1):
        if ep==WARMUP+1 and adapt: model.set_trainable(True)
        for group in opt.param_groups:
            clock=(ep-1)/max(1,MAX_EPOCHS-1) if group['kind']=='head' else max(0,ep-WARMUP-1)/max(1,MAX_EPOCHS-WARMUP-1)
            group['lr']=group['base_lr']*(.1+.9*(1+math.cos(math.pi*min(clock,1.)))/2)
        frozen=model.cacheable(); xx=ex if frozen else x; model.train(); losses=[]
        for a,b,c in DataLoader(TensorDataset(xx,z,m),batch_size=BATCH,shuffle=True,num_workers=0):
            a,b,c=a.to(DEVICE),b.to(DEVICE),c.to(DEVICE); opt.zero_grad(set_to_none=True)
            p=model.from_features(a) if frozen else model(a)
            loss=masked_loss(p,b,c,mu,sd,rs,wt,hp['loss'])
            if model.gate_active: loss=loss+hp['gate_reg']*model.regularizer()
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
            loss.backward(); norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],3.,error_if_nonfinite=True); opt.step(); losses.append(float(loss.detach()))
        sc=np.nan
        if val is not None:
            sc=score_val(predict_z(model,ev if frozen else vx,frozen),vy,vm,pp)
            eligible=(not adapt) or ep>=WARMUP+2
            if eligible and sc<best-1e-5: best,best_epoch,best_state,wait=sc,ep,cpu_state(model),0
            elif eligible: wait+=1
        hist.append({'Epoch':ep,'Train_Loss':np.mean(losses),'Validation_Score':sc,'Trainable_Encoder_Layers':model.n,'Tokenizer_Adapted':model.tokenizer,'Gate_Active':model.gate_active,'Head_LR':opt.param_groups[0]['lr'],'Trainable_Parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)})
        if val is not None and wait>=PATIENCE: break
    if val is not None:
        if best_state is None: raise RuntimeError('No eligible validation checkpoint')
        model.load_state_dict(best_state); model.set_trainable(adapt and best_epoch>WARMUP)
    model.eval()
    return model,pp,best,best_epoch if val is not None else duration,pd.DataFrame(hist)

# ===== Nested, site-safe tuning; LORO uses geographic inner validation =====
def purge_groups(g,a,b): return a[~np.isin(g[a],np.unique(g[b]))]

def inner_pairs(ctx,idx,js,stage):
    g=ctx['groups']; r=ctx['regions']; M=ctx['M']; pairs=[]
    if stage=='LORO':
        # Use up to three eligible inner held-out regions, spanning region sample sizes.
        candidates=[]
        for reg in sorted(set(r[idx])):
            a=idx[r[idx]!=reg]; b=idx[r[idx]==reg]; a=purge_groups(g,a,b)
            if (M[a][:,js].sum(0)>=20).all() and (M[b][:,js].sum(0)>=3).all(): candidates.append((a,b))
        candidates.sort(key=lambda v:len(v[1]))
        if len(candidates)<2 and not QUICK_CHECK: raise ValueError('Too few eligible geographic inner splits for LORO; inspect regional labels')
        if candidates: pairs=[candidates[i] for i in np.unique(np.linspace(0,len(candidates)-1,min(INNER_FOLDS,len(candidates))).round().astype(int))]
    else:
        cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=BASE_SEED+11)
        for a,b in cv.split(np.zeros(len(idx)),r[idx],g[idx]): pairs.append((idx[a],idx[b]))
        pairs=pairs[:INNER_FOLDS]
    if not pairs: raise ValueError('No eligible inner validation splits')
    for a,b in pairs:
        if set(g[a])&set(g[b]): raise RuntimeError('Inner site leakage')
        if (M[a][:,js].sum(0)<20).any() or (M[b][:,js].sum(0)<3).any(): raise ValueError('Insufficient inner-fold label count')
    return pairs

def tune(ctx,idx,js,name,dest,stage):
    dest.mkdir(parents=True,exist_ok=True); pairs=inner_pairs(ctx,idx,js,stage)
    audit=[]
    for k,(a,b) in enumerate(pairs):
        for role,ids in [('Fit',a),('Validation',b)]: audit.append(pd.DataFrame({'Inner_Fold':k+1,'Role':role,'ID':ctx['df'].ID.iloc[ids].to_numpy(),'Region_ID':ctx['regions'][ids]}))
    pd.concat(audit).to_csv(dest/'Inner_Splits.csv',index=False)
    storage='sqlite:///'+str((dest/'Study.sqlite3').resolve()).replace('\\','/')
    study=optuna.create_study(direction='minimize',study_name='HyperSL_V2',storage=storage,load_if_exists=True,sampler=optuna.samplers.TPESampler(seed=BASE_SEED,n_startup_trials=10))
    # A compact, controlled search focused on pretrained HyperSL fine-tuning.
    # No extra learned spectral gate, tokenizer fine-tuning, or auxiliary feature head.
    base={'window':'full','scaling':'band_minmax','hidden':128,'dropout':.1,
          'head_lr':.0005,'enc_lr':.00001,'wd':.0001,'loss':'log_huber',
          'unfreeze':0,'tokenizer':False,'aux':False,'gate':False,'gate_reg':.01}
    anchors=[base,
             {**base,'unfreeze':2,'loss':'hybrid_huber'},
             {**base,'unfreeze':4,'head_lr':.0003,'enc_lr':.000005,'loss':'hybrid_huber'},
             {**base,'unfreeze':2,'scaling':'global_scale','loss':'log_huber'}]
    if not study.trials:
        for h in anchors[:min(len(anchors),N_TRIALS)]: study.enqueue_trial(h)
    for old in study.get_trials(deepcopy=False,states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(old.number,state=optuna.trial.TrialState.FAIL)
    feature_cache=OrderedDict()
    def objective(t):
        hp={'window':t.suggest_categorical('window',['full']),
            'scaling':t.suggest_categorical('scaling',['band_minmax','global_scale']),
            'hidden':t.suggest_categorical('hidden',[128,256]),
            'dropout':t.suggest_float('dropout',.05,.20),
            'head_lr':t.suggest_float('head_lr',2e-4,8e-4,log=True),
            'enc_lr':t.suggest_float('enc_lr',2e-6,2e-5,log=True),
            'wd':t.suggest_float('wd',1e-6,1e-3,log=True),
            'loss':t.suggest_categorical('loss',['log_huber','hybrid_huber']),
            'unfreeze':t.suggest_categorical('unfreeze',[0,2,4]),
            'tokenizer':t.suggest_categorical('tokenizer',[False]),
            'aux':t.suggest_categorical('aux',[False]),
            'gate':t.suggest_categorical('gate',[False]),
            'gate_reg':t.suggest_float('gate_reg',.001,.05,log=True)}
        scores=[]; epochs=[]
        for k,(a,b) in enumerate(pairs):
            try:
                model,pp,sc,ep,hist=fit_model(ctx,a,js,name,hp,BASE_SEED+k,val=b,feat_cache=feature_cache)
            except FloatingPointError as exc:
                t.set_user_attr('failure',str(exc)); return float('inf')
            except RuntimeError as exc:
                if 'non-finite' not in str(exc).lower(): raise
                t.set_user_attr('failure',str(exc)); return float('inf')
            hist.to_csv(dest/f'Trial_{t.number:03d}_Inner_{k+1}_History.csv',index=False)
            scores.append(sc); epochs.append(ep); del model; gc.collect()
            if DEVICE.type=='cuda': torch.cuda.empty_cache()
        t.set_user_attr('epochs',int(round(np.median(epochs)))); t.set_user_attr('fold_scores',scores); return float(np.mean(scores))
    completed=sum(t.state.is_finished() for t in study.trials)
    if completed<N_TRIALS: study.optimize(objective,n_trials=N_TRIALS-completed,gc_after_trial=True,callbacks=[lambda st,t: print(stage,name,dest.parent.name,'trial',t.number,'score',t.value,flush=True)])
    trials=study.trials_dataframe(); trials.to_csv(dest/'Trials.csv',index=False)
    valid=trials[np.isfinite(pd.to_numeric(trials['value'],errors='coerce'))]
    if valid.empty: raise RuntimeError(f'No viable HPO configuration: {dest}')
    valid.sort_values('value').groupby('params_window',as_index=False).first().to_csv(dest/'Best_By_Window.csv',index=False)
    valid.sort_values('value').groupby('params_unfreeze',as_index=False).first().to_csv(dest/'Best_By_Unfreeze.csv',index=False)
    if N_TRIALS>=len(anchors):
        trials[trials.number.isin(range(len(anchors)))].to_csv(dest/'Controlled_Anchor_Trials.csv',index=False)
    t=study.best_trial; save_json(dest/'Best.json',{'hp':t.params,'epochs':t.user_attrs['epochs'],'score':t.value,'n_inner_folds':len(pairs)})
    return t.params,t.user_attrs['epochs']

# ===== Model evaluation and site-grouped split-conformal uncertainty =====

def metrics(df,t):
    y=pd.to_numeric(df[t+'_Observed'],errors='coerce').to_numpy(float)
    p=pd.to_numeric(df[t+'_P50'],errors='coerce').to_numpy(float)
    good=np.isfinite(y)&(y>0)&np.isfinite(p)&(p>0)
    n=int(good.sum()); bad=int((np.isfinite(y)&(y>0)).sum()-n)
    if n==0: return {'N':0,'Invalid_Predictions':bad}
    y=y[good]; p=p[good]
    r=p-y; lr=np.log10(p/y); mid=float(np.median(lr))
    out={'N':n,'Invalid_Predictions':bad,
         'R2':float(r2_score(y,p)) if n>1 and np.ptp(y)>0 else np.nan,
         'RMSE':float(np.sqrt(np.mean(r*r))),'MAE':float(np.mean(abs(r))),
         'R2_log10':float(r2_score(np.log10(y),np.log10(p))) if n>1 and np.ptp(y)>0 else np.nan,
         'RMSE_log10':float(np.sqrt(np.mean(lr*lr))),'MAE_log10':float(np.mean(abs(lr))),
         'Bias_raw':float(r.mean()),'Bias_log10':float(np.log10(p/y).mean()),
         'MdSA_pct':float(100*np.expm1(np.log(10)*np.median(abs(lr)))),
         'SSPB_pct':float(100*np.sign(mid)*np.expm1(np.log(10)*abs(mid))),
         'Slope_raw':float(np.polyfit(y,p,1)[0]) if n>2 and np.std(y)>0 else np.nan,
         'Overprediction_pct':float(100*np.mean(r>0)),
         'Underprediction_pct':float(100*np.mean(r<0))}
    lower_col,upper_col=t+'_PI90_Lower',t+'_PI90_Upper'
    if lower_col in df and upper_col in df:
        lo=pd.to_numeric(df[lower_col],errors='coerce').to_numpy(float)[good]
        hi=pd.to_numeric(df[upper_col],errors='coerce').to_numpy(float)[good]
        if not (np.isfinite(lo).all() and np.isfinite(hi).all() and (lo>0).all() and (lo<=hi).all()):
            raise ValueError('Invalid calibrated PI90 bounds for '+t)
        cover=(y>=lo)&(y<=hi); width=hi-lo
        score=width+2/ALPHA*np.maximum(lo-y,0)+2/ALPHA*np.maximum(y-hi,0)
        log_y,log_lo,log_hi=np.log10(y),np.log10(lo),np.log10(hi)
        logwidth=log_hi-log_lo
        logscore=logwidth+2/ALPHA*np.maximum(log_lo-log_y,0)+2/ALPHA*np.maximum(log_y-log_hi,0)
        out.update(PI90_Coverage_pct=float(100*cover.mean()),PICP90_pct=float(100*cover.mean()),
                   PI90_MeanWidth=float(width.mean()),MPIW90=float(width.mean()),
                   PI90_MeanLogWidth=float(logwidth.mean()),
                   IntervalScore90=float(score.mean()),IntervalScore90_log10=float(logscore.mean()))
    return out


def calibration_partition(ctx,outer_fit,js,seed):
    """Site-group-disjoint fit/cal split WITHIN the outer training partition."""
    outer_fit=np.asarray(outer_fit,dtype=int)
    g=ctx['groups'][outer_fit]; r=ctx['regions'][outer_fit]; m=ctx['M']
    cv=StratifiedGroupKFold(n_splits=CAL_SPLITS,shuffle=True,random_state=int(seed))
    choices=[]
    for a,b in cv.split(np.zeros(len(outer_fit)),r,g):
        fit=outer_fit[a]; cal=outer_fit[b]
        fit_counts=m[fit][:,js].sum(0); cal_counts=m[cal][:,js].sum(0)
        if (fit_counts<25).any() or (cal_counts<MIN_CAL_LABELS).any(): continue
        if set(ctx['groups'][fit])&set(ctx['groups'][cal]): continue
        # Favor calibration fraction near 1/6 with geographic coverage where possible.
        coverage=len(set(ctx['regions'][cal])); ratio=len(cal)/len(outer_fit)
        score=abs(ratio-1/CAL_SPLITS)+.015*(len(set(r))-coverage)
        choices.append((score,fit,cal))
    if not choices:
        raise ValueError('No valid grouped calibration split; audit target label counts and site groups.')
    _,fit,cal=min(choices,key=lambda x:x[0])
    if np.intersect1d(fit,cal).size or len(fit)+len(cal)!=len(outer_fit):
        raise AssertionError('Fit/cal partition is invalid')
    return fit,cal


def conformal_calibrate(ctx,cal_idx,js,cal_predictions,outdir):
    """Target-specific marginal 90% split conformal in log10 units."""
    y=ctx['Y'][cal_idx]; m=ctx['M'][cal_idx]
    output={}; rows=[]
    for j,k in enumerate(js):
        t=TARGETS[k]; p=np.asarray(cal_predictions[:,j],float)
        ok=m[:,k]&np.isfinite(p)&(p>0)
        obs=y[ok,k]; pp=p[ok]
        if len(obs)<MIN_CAL_LABELS: raise ValueError(f'Too few calibration observations for {t}: {len(obs)}')
        residual=np.abs(np.log10(obs)-np.log10(pp))
        n=len(residual); order=min(n-1,math.ceil((n+1)*(1-ALPHA))-1)
        q=float(np.sort(residual)[order]); output[t]={'q_log10':q,'N':n,'alpha':ALPHA,'rank':order+1}
        ids=ctx['df'].ID.iloc[cal_idx].astype(str).to_numpy()[ok]
        region=ctx['regions'][cal_idx][ok]
        for ii,reg,o,pred,rr in zip(ids,region,obs,pp,residual):
            rows.append({'ID':ii,'Region_ID':reg,'Target':t,'Observed':o,'Predicted':pred,'Absolute_Log10_Residual':rr})
    pd.DataFrame(rows).to_csv(outdir/'Calibration_Observations.csv',index=False)
    save_json(outdir/'Conformal_Thresholds.json',output)
    return output


def make_frame(src,idx,js,q,conf,partition):
    """q: deterministic point predictions [nrows, n_selected_targets]."""
    cols=[c for c in ['ID','Dataset_ID','Site_name','Latitude','Longitude','Region_ID','Region_Name'] if c in src['df']]
    df=src['df'].iloc[idx][cols].reset_index(drop=True).copy()
    df.insert(0,'Source_Row_Index',idx); df['Partition']=partition
    if len(q)!=len(idx):raise AssertionError('Prediction length does not match subset')
    for j,k in enumerate(js):
        t=TARGETS[k]; yy=src['Y'][idx,k]; pp=np.asarray(q[:,j],dtype=float)
        if not np.isfinite(pp).all() or (pp<=0).any():raise FloatingPointError('Nonpositive point prediction for '+t)
        halfwidth=conf[t]['q_log10']
        lo=pp/10**halfwidth; hi=pp*10**halfwidth
        df[t+'_Observed']=yy; df[t+'_P50']=pp
        df[t+'_PI90_Lower']=lo; df[t+'_PI90_Upper']=hi
        df[t+'_Residual']=np.where(np.isfinite(yy),pp-yy,np.nan)
        df[t+'_LogResidual']=np.where(np.isfinite(yy),np.log10(pp/np.where(np.isfinite(yy),yy,1)),np.nan)
    return df


def partition(ctx,stage,name,js,outer_fit_idx,eval_idx,source,dest):
    dest.mkdir(parents=True,exist_ok=True)
    a=np.asarray(outer_fit_idx,dtype=int); b=np.asarray(eval_idx,dtype=int)
    if stage!='Independent_Test' and set(ctx['groups'][a])&set(ctx['groups'][b]):
        raise RuntimeError('Site group overlap across outer fit and evaluation: '+stage)
    ident={'version':VERSION,'stage':stage,'model':name,'fit_IDs':ctx['df'].ID.iloc[a].astype(str).tolist(),
           'eval_IDs':source['df'].ID.iloc[b].astype(str).tolist(),
           'run_identity':ctx['identity']}
    ident_file=dest/'Partition_Identity.json'; done=dest/'Predictions.csv'
    if ident_file.exists() and json.loads(ident_file.read_text())!=ident:
        raise RuntimeError('Partition changed; use a fresh output directory: '+str(dest))
    if done.exists() and (dest/'Conformal_Thresholds.json').exists() and ident_file.exists():
        return pd.read_csv(done,low_memory=False,dtype={'ID':str,'Region_ID':str})
    save_json(ident_file,ident)
    # Crucial: calibration observations are excluded from tuning and ALL model fitting.
    fit_idx,cal_idx=calibration_partition(ctx,a,js,seed=BASE_SEED+71)
    pd.DataFrame({'ID':ctx['df'].ID.iloc[np.r_[fit_idx,cal_idx]].astype(str).to_numpy(),
                  'Region_ID':ctx['regions'][np.r_[fit_idx,cal_idx]],
                  'Subset':['Fit']*len(fit_idx)+['Calibration']*len(cal_idx)}).to_csv(dest/'Fit_Calibration_Assignment.csv',index=False)
    conf_file=dest/'HPO'/'Best.json'
    if conf_file.exists():
        best=json.loads(conf_file.read_text()); hp,epochs=best['hp'],int(best['epochs'])
    else: hp,epochs=tune(ctx,fit_idx,js,name,dest/'HPO',stage)
    # One member/seed per stage partition. No deep ensemble here.
    seed=SEEDS[0]; ck=dest/f'HyperSL_Finetuned_seed_{seed}.pt'
    if ck.exists():
        pack=torch.load(ck,map_location='cpu',weights_only=False)
        if (pack['hp']!=hp or pack['epochs']!=epochs or pack['version']!=VERSION or
            pack['official']['checkpoint_sha256']!=ctx['official']['checkpoint_sha256'] or
            pack.get('fit_hash')!=hashlib.sha256(ctx['df'].ID.iloc[fit_idx].astype(str).str.cat(sep='|').encode()).hexdigest()):
            raise RuntimeError('Stale fine-tuned model: '+str(ck))
        pp=pack['preprocessing']; model=HyperSLRegressor(ctx['enc'],ctx['state'],len(js),hp,pp).to(DEVICE)
        model.load_state_dict(pack['state_dict'],strict=True)
        model.set_trainable(epochs>WARMUP and bool(hp['unfreeze'] or hp['tokenizer'] or hp['gate']))
    else:
        model,pp,_,_,hist=fit_model(ctx,fit_idx,js,name,hp,seed,epochs=epochs,feat_cache=OrderedDict())
        hist.to_csv(dest/'Training_History.csv',index=False)
        pack={'state_dict':cpu_state(model),'hp':hp,'epochs':epochs,'preprocessing':pp,
              'seed':seed,'official':ctx['official'],'version':VERSION,
              'fit_hash':hashlib.sha256(ctx['df'].ID.iloc[fit_idx].astype(str).str.cat(sep='|').encode()).hexdigest()}
        tmp=ck.with_suffix('.tmp'); torch.save(pack,tmp);tmp.replace(ck)
    def infer(X):
        return raw_from_z(predict_z(model,torch.from_numpy(transform(X,pp))),pp)
    cal_pred=infer(ctx['X'][cal_idx]); conf=conformal_calibrate(ctx,cal_idx,js,cal_pred,dest)
    pred=infer(source['X'][b]); d=make_frame(source,b,js,pred,conf,dest.name)
    # In-sample diagnostics (only fit observations); never used to select hyperparameters.
    fitted=infer(ctx['X'][fit_idx]); f=make_frame(ctx,fit_idx,js,fitted,conf,'Fit')
    f.to_csv(dest/'Fit_Predictions.csv',index=False)
    summary=[]
    for t in [TARGETS[j] for j in js]:
        train_m=metrics(f,t); eval_m=metrics(d,t)
        summary.append({'Target':t,'Train_N':train_m['N'],'Evaluation_N':eval_m['N'],
                        'Train_R2':train_m.get('R2'),'Evaluation_R2':eval_m.get('R2'),
                        'R2_Gap':train_m.get('R2',np.nan)-eval_m.get('R2',np.nan),
                        'Train_RMSE':train_m.get('RMSE'),'Evaluation_RMSE':eval_m.get('RMSE'),
                        'Calibration_N':conf[t]['N'],'Calibration_Q_Log10':conf[t]['q_log10'],
                        'Evaluation_PI90_Coverage_pct':eval_m.get('PI90_Coverage_pct'),
                        'Evaluation_MPIW90':eval_m.get('MPIW90')})
    pd.DataFrame(summary).to_csv(dest/'Generalization_and_Coverage.csv',index=False)
    save_json(dest/'Configuration.json',{'hp':hp,'epochs':epochs,'seed':seed,'n_members':1,
                                       'training_rows':len(fit_idx),'calibration_rows':len(cal_idx),
                                       'evaluation_rows':len(b),'conformal_alpha':ALPHA,
                                       'interval_note':'Per-target marginal log10 split conformal. Geographic shift coverage not guaranteed.'})
    print(f'[{stage}] {name} {dest.name}: seed={seed}, epochs={epochs}, fit={len(fit_idx)}, calibrate={len(cal_idx)}, evaluate={len(b)}',flush=True)
    tmp=dest/'Predictions.tmp';d.to_csv(tmp,index=False);tmp.replace(done)
    del model;gc.collect()
    if DEVICE.type=='cuda':torch.cuda.empty_cache()
    return d


def reference_assignment(tr,X,r,g):
    """Use the SAME site-grouped 5-fold partition as MDN if available."""
    path=Path(REFERENCE_FOLDS) if REFERENCE_FOLDS else None
    if path and path.is_file():
        f=pd.read_csv(path,dtype={'ID':str})
        fc=next((c for c in ['Fold','CV_Fold','Fold_ID','fold'] if c in f),None)
        if fc is None or 'ID' not in f or f.ID.duplicated().any() or set(tr.ID)!=set(f.ID):
            raise ValueError('Reference fold IDs/columns do not match development data')
        labels=f.set_index('ID').loc[tr.ID,fc].astype(str).str.extract(r'^(?:Fold[_ -]?)?(\d+)$',expand=False)
        if labels.isna().any():raise ValueError('Cannot parse reference fold labels')
        ass=labels.astype(int).to_numpy()
        if set(ass)==set(range(5)):ass+=1
        if set(ass)!=set(range(1,6)):raise ValueError('Expected exactly five reference folds')
        source={'mode':'reference','path':str(path),'sha256':sha(path)}
    else:
        if REQUIRE_REFERENCE_FOLDS and not QUICK_CHECK:
            raise FileNotFoundError(f'MDN reference fold file missing: {path}. Set REFERENCE_FOLDS to its real location, or explicitly allow new folds.')
        warnings.warn('MDN fold file absent: regenerated folds must be audited before paired comparison')
        ass=np.zeros(len(tr),int)
        cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=BASE_SEED)
        for k,(_,b) in enumerate(cv.split(X,r,g),1):ass[b]=k
        source={'mode':'regenerated_unverified'}
    for k in range(1,6):
        if set(g[ass!=k])&set(g[ass==k]):
            raise RuntimeError('Reference fold assignment conflicts with site/duplicate groups')
    return ass,source


def core_fingerprint():
    objects=[fit_pp,transform,HyperSLRegressor,masked_loss,fit_model,tune,inner_pairs,metrics,
             calibration_partition,conformal_calibrate,make_frame,partition,reference_assignment]
    try:return hashlib.sha256(''.join(inspect.getsource(o) for o in objects).encode()).hexdigest()
    except (OSError,TypeError):return VERSION


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    tr,c,w,X,Y,M,h=read_data(TRAIN_CSV)
    te,c2,w2,XT,YT,MT,ht=read_data(TEST_CSV)
    if (len(tr),len(te))!=(6811,1700) or c!=c2:
        raise ValueError('Expected final 6811/1700 CSVs with identical 127 ordered bands')
    if set(tr.ID.astype(str))&set(te.ID.astype(str)) or np.intersect1d(h,ht).size:
        raise ValueError('Train/test duplicate IDs or spectral overlap')
    g=groups_for(tr,h);regions_array=tr.Region_ID.astype(str).to_numpy();regions=sorted(set(regions_array))
    if len(regions)!=6:raise ValueError(f'Expected six regions, found {regions}')
    if not set(te.Region_ID.astype(str)).issubset(regions):raise ValueError('Unexpected test region')
    both=pd.concat([tr,te],ignore_index=True)
    gg=groups_for(both,np.concatenate([h,ht])); shared=set(gg[:len(tr)])&set(gg[len(tr):])
    (OUT/'QC').mkdir(exist_ok=True)
    both.loc[np.isin(gg,list(shared)),['ID','Dataset_ID','Site_name','Region_ID']].to_csv(OUT/'QC'/'Shared_Group_Observations.csv',index=False)
    save_json(OUT/'QC'/'Holdout_Independence.json',{'shared_groups':len(shared),
             'site_independent':not bool(shared),'note':'Observation holdout; site overlap possible, no claim of site-independent external testing.'})
    if shared:warnings.warn(f'{len(shared)} shared train/test site groups; holdout is NOT completely site independent')
    fold_assignment,fold_source=reference_assignment(tr,X,regions_array,g)
    save_json(OUT/'QC'/'Fold_Source.json',fold_source)
    enc,state,official=setup_official()
    ident={'version':VERSION,'code_hash':core_fingerprint(),
           'train':sha(TRAIN_CSV),'test':sha(TEST_CSV),'official':official['checkpoint_sha256'],
           'official_source':official['source']['sha256'],'fold_source':fold_source,
           'fold_assignment_sha256':hashlib.sha256(fold_assignment.astype('int64').tobytes()).hexdigest(),
           'seeds':SEEDS,'max_epochs':MAX_EPOCHS,'warmup':WARMUP,'patience':PATIENCE,
           'n_trials':N_TRIALS,'inner_splits':INNER_FOLDS,'calibration_splits':CAL_SPLITS,
           'alpha':ALPHA,'batch':BATCH,'torch_version':str(torch.__version__)}
    identity_file=OUT/'Run_Identity.json'
    if identity_file.exists() and json.loads(identity_file.read_text())!=ident:
        raise RuntimeError('Run identity mismatch. This is a new experiment: use its separate output directory.')
    save_json(identity_file,ident)
    print('Device:',DEVICE,'Seed:',SEEDS[0], 'Official HyperSL checkpoint:',official['checkpoint_reference'],flush=True)
    print('Development labels:',M.sum(0),'Independent test labels:',MT.sum(0),flush=True)
    ctx={'df':tr,'cols':c,'waves':w,'X':X,'Y':Y,'M':M,'groups':g,'regions':regions_array,
         'enc':enc,'state':state,'official':official,'identity':ident}
    test={'df':te,'X':XT,'Y':YT,'M':MT}
    cv_parts=[(f'Fold_{k}',np.flatnonzero(fold_assignment!=k),np.flatnonzero(fold_assignment==k)) for k in range(1,6)]
    pd.DataFrame({'ID':tr.ID,'Region_ID':regions_array,'Site_Group':g,
                  'CV_Fold':fold_assignment}).to_csv(OUT/'QC'/'SiteGrouped_Fold_Assignments.csv',index=False)
    stages=[]
    if RUN_5FOLD:stages.append(('5Fold',cv_parts,ctx))
    if RUN_LORO:
        lor=[];purged=[]
        for reg in regions:
            a=np.flatnonzero(regions_array!=reg);b=np.flatnonzero(regions_array==reg)
            cleaned=purge_groups(g,a,b)
            purged.extend({'Heldout_Region':reg,'ID':tr.ID.iloc[i]} for i in np.setdiff1d(a,cleaned))
            lor.append((str(reg),cleaned,b))
        pd.DataFrame(purged,columns=['Heldout_Region','ID']).to_csv(OUT/'QC'/'LORO_Purged_Training_IDs.csv',index=False)
        stages.append(('LORO',lor,ctx))
    if RUN_TEST:stages.append(('Independent_Test',[('Final',np.arange(len(tr)),np.arange(len(te)))],test))
    stage_metrics=[];all_long=[];all_config=[]
    for stage,parts,src in stages:
        stage_folder=OUT/stage;stage_folder.mkdir(exist_ok=True)
        pooled_metrics=[];regional_metrics=[];part_metrics=[];frames={}
        for name,js in EXPS.items():
            segments=[]
            for label,a,b in parts:
                d=partition(ctx,stage,name,js,a,b,src,stage_folder/name/label)
                segments.append(d)
                setting=json.loads((stage_folder/name/label/'Configuration.json').read_text())
                all_config.append({'Stage':stage,'Model':name,'Partition':label,
                                   'Selected_Epochs':setting['epochs'],'FineTuning_Seed':setting['seed'],
                                   'Train_Rows':setting['training_rows'],'Calibration_Rows':setting['calibration_rows'],
                                   'Evaluation_Rows':setting['evaluation_rows'],
                                   'Unfrozen_Blocks':setting['hp']['unfreeze'],
                                   'Learning_Rate':setting['hp']['head_lr']})
                for j in js:
                    t=TARGETS[j];part_metrics.append({'Stage':stage,'Model':name,'Target':t,'Partition':label,**metrics(d,t)})
            d=pd.concat(segments,ignore_index=True).sort_values('Source_Row_Index').reset_index(drop=True)
            if (len(d)!=len(src['df']) or d.Source_Row_Index.duplicated().any() or
                not np.array_equal(d.Source_Row_Index.to_numpy(),np.arange(len(src['df'])))):
                raise RuntimeError('Incomplete or duplicated evaluation records for '+stage+' '+name)
            d.to_csv(stage_folder/name/'Pooled_Predictions.csv',index=False);frames[name]=d
            for j in js:
                t=TARGETS[j]
                pooled_metrics.append({'Stage':stage,'Model':name,'Target':t,'Subset':'ALL',**metrics(d,t)})
                for reg,part in d.groupby('Region_ID'):
                    regional_metrics.append({'Stage':stage,'Model':name,'Target':t,'Region_ID':reg,**metrics(part,t)})
                q=d[['ID','Region_ID','Partition',t+'_Observed',t+'_P50',t+'_PI90_Lower',t+'_PI90_Upper',t+'_Residual',t+'_LogResidual']].copy()
                q.columns=['ID','Region_ID','Partition','Observed','Predicted_P50','PI90_Lower','PI90_Upper','Residual','LogResidual']
                q.insert(0,'Target',t);q.insert(0,'Model',name);q.insert(0,'Stage',stage)
                all_long.append(q)
        # Paired individual-vs-joint comparison on exactly matching observations.
        compare=[]
        for t in TARGETS:
            ind=frames['Individual_'+t]; joint=frames['Joint_PartialLabels']
            cc_ids=set(joint.loc[joint[[v+'_Observed' for v in TARGETS]].notna().all(axis=1),'ID'].astype(str))
            for subset in ('TargetAvailable','ThreeTargetsObserved'):
                aa=ind[ind[t+'_Observed'].notna()];bb=joint[joint[t+'_Observed'].notna()]
                if subset=='ThreeTargetsObserved':aa=aa[aa.ID.astype(str).isin(cc_ids)];bb=bb[bb.ID.astype(str).isin(cc_ids)]
                aa=aa.sort_values('Source_Row_Index');bb=bb.sort_values('Source_Row_Index')
                if not np.array_equal(aa.ID.astype(str).to_numpy(),bb.ID.astype(str).to_numpy()):
                    raise RuntimeError('Joint versus individual ID mismatch for '+t)
                for variant,view in [('Individual',aa),('Joint',bb)]:
                    compare.append({'Stage':stage,'Target':t,'Dataset':subset,'Variant':variant,**metrics(view,t)})
        pd.DataFrame(compare).to_csv(stage_folder/'Joint_vs_Individual.csv',index=False)
        pd.DataFrame(pooled_metrics).to_csv(stage_folder/'Main_Pooled_Metrics.csv',index=False)
        pd.DataFrame(regional_metrics).to_csv(stage_folder/'Regional_Metrics.csv',index=False)
        pd.DataFrame(part_metrics).to_csv(stage_folder/'Partition_Metrics.csv',index=False)
        stage_metrics.extend(pooled_metrics)
        pd.DataFrame(stage_metrics).to_csv(OUT/'All_Stages_All_Metrics.csv',index=False)
        pd.concat(all_long, ignore_index=True).to_csv(
    OUT / 'All_Plotting_Data.csv',
    index=False
)
        pd.DataFrame(all_config).to_csv(OUT/'All_Selected_Configurations.csv',index=False)
        print(f'[DONE] {stage} | {len(frames)} retrieval configurations',flush=True)
    print('ALL DONE. Results:',OUT,flush=True)
    print('Important: 90% split-conformal coverage is marginal under exchangeability; geographic LORO shift can reduce coverage.',flush=True)
    print('Independent test is observation-held-out, not guaranteed new-site or cross-sensor validation.',flush=True)


if __name__=='__main__':
    run()
