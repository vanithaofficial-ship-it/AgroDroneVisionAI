import argparse,json,random
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader,TensorDataset
from sklearn.metrics import f1_score,roc_auc_score,average_precision_score
from .core import CropHealthNet,features,pseudo_mask,loss

def demo(root):
    root.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(0); rows=[]
    for d in ['vineyard','soybean']:
        for g in range(6):
            for t in range(6):
                y=int(g%2==0 and t>=3); x=rng.uniform(.2,.6,(5,64,64)).astype('float32'); yy,xx=np.ogrid[:64,:64]; m=((xx-32)**2+(yy-32)**2<144)*y; x[0]+=m*.25; x[4]-=m*.15
                if d=='soybean': x[3:]=0
                name=f'{d}_{g}_{t}'; np.save(root/f'{name}.npy',x); np.save(root/f'{name}_mask.npy',m); rows.append(dict(dataset=d,tile_id=name,group=f'{d}_{g}',plot=f'{d}_{g}',flight=f'{d}_{g}_{t}',date=str(pd.Timestamp('2025-01-01')+pd.Timedelta(days=t*3)),split=['train','val','test'][min(g//2,2)],image=f'{name}.npy',label=y,severity=y,mask=f'{name}_mask.npy',teacher_prob=.85 if y else .1,synthetic=True))
    pd.DataFrame(rows).to_csv(root/'manifest.csv',index=False)

def read_image(path):
    if path.suffix=='.npy': return np.load(path).astype('float32')
    import rasterio
    with rasterio.open(path) as f: return f.read().astype('float32')

def load(root,df,split,soy,stats):
    data=[]
    for r in df[df.split==split].itertuples():
        x=read_image(root/r.image); assert x.ndim==3 and x.shape[0] in (3,5); x=np.pad(x,((0,5-x.shape[0]),(0,0),(0,0))); x=np.clip((x-stats[0][:,None,None])/np.maximum(stats[1]-stats[0],1e-6)[:,None,None],0,1); x[3:]=0 if soy else x[3:]; mask=np.array([1,1,1,not soy,not soy],np.float32); q=getattr(r,'teacher_prob',-1) if soy and split=='train' else -1; q=-1 if pd.isna(q) else q
        if split=='train':
            # Spectral stress proxy unless externally generated activation is supplied.
            a=x[0]-x[1]; a=(a-a.min())/(np.ptp(a)+1e-6); ap=getattr(r,'activation',None); a=np.load(root/ap) if isinstance(ap,str) else a; m=pseudo_mask(x,a,r.label,q if q>=0 else None,segments=min(400,x.shape[1]*x.shape[2]//16))
        else:
            mp=getattr(r,'mask',None); m=np.load(root/mp) if isinstance(mp,str) else np.full(x.shape[1:],-1)
        data.append((features(x,soy),mask,r.label,m.astype('float32'),getattr(r,'severity',-1),q))
    return TensorDataset(*[torch.tensor(np.stack(v)) for v in zip(*data)])

def run(root,out,epochs,seed,width,batch,passes,device):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed); torch.set_num_threads(2); out.mkdir(parents=True,exist_ok=True); df=pd.read_csv(root/'manifest.csv'); assert not df.tile_id.duplicated().any(); results={}
    for d,sub in df.groupby('dataset'):
        for key in ['group','plot','flight']:
            if (sub.groupby(key).split.nunique()>1).any(): raise ValueError(f'Leakage: {key}')
        soy=d=='soybean'; raw=[]
        for r in sub[sub.split=='train'].itertuples():
            x=read_image(root/r.image); x=np.pad(x,((0,5-x.shape[0]),(0,0),(0,0))); raw.append(x.reshape(5,-1)[:,::16])
        stats=np.percentile(np.concatenate(raw,1),[2,98],axis=1).astype('float32'); train,val,test=[load(root,sub,s,soy,stats) for s in ['train','val','test']]; model=CropHealthNet(width).to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-4); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs); best=-1; history=[]
        def predict(ds):
            model.eval(); ys=[]; ps=[]; ms=[]; ss=[]; us=[]
            with torch.no_grad():
                for x,mask,y,m,s,q in DataLoader(ds,batch_size=batch):
                    x,mask=x.to(device),mask.to(device); o=model(x,mask); model.drop.train(); p=torch.stack([model(x,mask)['cls'].softmax(1)[:,1] for _ in range(passes)]); model.drop.eval(); ys.extend(y.numpy()); ps.extend(p.mean(0).cpu().numpy()); us.extend(p.var(0,unbiased=False).cpu().numpy()); ms.extend(m.numpy()); ss.extend(o['seg'].sigmoid().cpu().numpy())
            return np.array(ys),np.array(ps),np.array(ms),np.array(ss),np.array(us)
        for e in range(epochs):
            model.train(); ls=[]
            for x,mask,y,m,s,q in DataLoader(train,batch_size=batch,shuffle=True):
                x,mask,y,m,s,q=[v.to(device) for v in (x,mask,y,m,s,q)]; opt.zero_grad(); o=model(x,mask); other=model(x.flip(-1),mask); l=loss(model,o,y,m,s,q,other); l.backward(); opt.step(); ls.append(l.item())
            sched.step(); y,p,m,s,u=predict(val); score=f1_score(y,p>=.5,average='macro'); history.append(dict(epoch=e+1,loss=float(np.mean(ls)),val_f1=score));
            if score>best: best=score; torch.save({'model':model.state_dict(),'stats':stats,'width':width},out/f'{d}.pt')
        model.load_state_dict(torch.load(out/f'{d}.pt',weights_only=False)['model']); y,p,_,_,_=predict(val); thresholds=np.linspace(.05,.95,91); threshold=max(thresholds,key=lambda t: ((p[y==1]>=t).mean() if (y==1).any() else 0)+((p[y==0]<t).mean() if (y==0).any() else 0)); y,p,m,s,u=predict(test); valid=m>=0; a=(s>=.5)&valid; b=(m==1)&valid; dice=float(2*(a&b).sum()/max(1,a.sum()+b.sum())) if valid.any() else None; results[d]=dict(macro_f1=f1_score(y,p>=threshold,average='macro'),auroc=roc_auc_score(y,p) if len(set(y))>1 else None,dice=dice,threshold=float(threshold)); pred=sub[sub.split=='test'].copy(); pred['risk']=p; pred['uncertainty']=u; pred.to_csv(out/f'{d}_predictions.csv',index=False); np.save(out/f'{d}_segmentation.npy',s); pd.DataFrame(history).to_csv(out/f'{d}_history.csv',index=False)
    (out/'metrics.json').write_text(json.dumps(results,indent=2)); print(results)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path('data/demo')); p.add_argument('--out',type=Path,default=Path('outputs/demo')); p.add_argument('--demo',action='store_true'); p.add_argument('--epochs',type=int,default=2); p.add_argument('--seed',type=int,default=0); p.add_argument('--width',type=int,default=16); p.add_argument('--batch',type=int,default=4); p.add_argument('--passes',type=int,default=3); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); a=p.parse_args();
    if a.demo: demo(a.data)
    run(a.data,a.out,a.epochs,a.seed,a.width,a.batch,a.passes,a.device)
if __name__=='__main__': main()
