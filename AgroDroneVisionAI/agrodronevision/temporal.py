"""Prefix-only penalized Gaussian mean change detection; no backdated alerts."""
import numpy as np
import pandas as pd

def alarms(risk,vi,mean,std,alpha=.6):
    risk=np.asarray(risk); vi=np.asarray(vi); z=(np.column_stack([risk[1:],-np.diff(vi)])-mean)/np.maximum(std,1e-6); s=z@np.array([alpha,1-alpha]); out=[]
    for n in range(4,len(s)+1):
        x=s[:n]; penalty=3*np.log(n); dp=np.full(n+1,np.inf); dp[0]=-penalty; paths=[[] for _ in range(n+1)]
        for j in range(2,n+1):
            for i in range(j-1):
                v=x[i:j]; cost=((v-v.mean())**2).sum(); score=dp[i]+cost+penalty
                if score<dp[j]: dp[j]=score; paths[j]=paths[i]+[i]
        if len(paths[n])>1:
            k=paths[n][-1]; pre=x[:k]; post=x[k:];
            if post.mean()-pre.mean()>=1.5*max(pre.std(),1e-6): out.append({'alarm_index':n,'change_index':k+1})
    return out

def moran(risk,weights):
    x=np.asarray(risk)-np.mean(risk); w=np.asarray(weights); den=(x*x).sum()*w.sum(); return float(len(x)*(w*x[:,None]*x[None,:]).sum()/den) if den else float('nan')

def main():
    import argparse,json
    p=argparse.ArgumentParser(); p.add_argument('csv'); p.add_argument('--out',default='alerts.json'); a=p.parse_args(); df=pd.read_csv(a.csv).sort_values('date'); train=df[df.split=='train']; v=[]
    for _,g in train.groupby('plot'): v.extend(np.column_stack([g.risk.to_numpy()[1:],-np.diff(g.vi)]))
    v=np.asarray(v); result=[]
    for plot,g in df[df.split=='test'].groupby('plot'):
        for event in alarms(g.risk,g.vi,v.mean(0),v.std(0)): result.append(dict(plot=plot,alarm_date=g.iloc[event['alarm_index']].date,change_date=g.iloc[event['change_index']].date))
    with open(a.out,'w') as f: json.dump(result,f,indent=2)
if __name__=='__main__': main()
