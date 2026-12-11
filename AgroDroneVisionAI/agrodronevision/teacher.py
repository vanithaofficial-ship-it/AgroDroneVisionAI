"""Train leaf classifier and register probabilities using plot/date metadata."""
import argparse
from pathlib import Path
import pandas as pd,numpy as np,torch
from PIL import Image

def main():
    from torchvision.models import convnext_tiny,ConvNeXt_Tiny_Weights
    from torchvision import transforms
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path); p.add_argument('--epochs',type=int,default=20); p.add_argument('--no-pretrained',action='store_true'); a=p.parse_args(); root=a.root; leaves=pd.read_csv(root/'leaves.csv'); tiles=pd.read_csv(root/'manifest.csv'); train=leaves[leaves.split=='train']; allowed=set(tiles[(tiles.split=='train')&(tiles.dataset=='soybean')]['plot']); train=train[train['plot'].isin(allowed)&train.label.between(0,4)]; device='cuda' if torch.cuda.is_available() else 'cpu'; model=convnext_tiny(weights=None if a.no_pretrained else ConvNeXt_Tiny_Weights.DEFAULT); model.classifier[-1]=torch.nn.Linear(768,5); model.to(device); tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])]); opt=torch.optim.Adam(model.parameters(),lr=1e-4)
    def batch(rows): return torch.stack([tf(Image.open(root/x).convert('RGB')) for x in rows.image]).to(device)
    for _ in range(a.epochs):
        model.train(); shuffled=train.sample(frac=1)
        for i in range(0,len(shuffled),12):
            rows=shuffled.iloc[i:i+12]; opt.zero_grad(); loss=torch.nn.functional.cross_entropy(model(batch(rows)),torch.tensor(rows.label.to_numpy(),device=device)); loss.backward(); opt.step()
    model.eval(); probs=[]
    with torch.no_grad():
        for i in range(0,len(train),12): probs.extend((1-(model(batch(train.iloc[i:i+12]))/4).softmax(1)[:,0]).cpu().numpy())
    train=train.assign(prob=probs); tiles['teacher_prob']=np.nan
    for i,r in tiles.iterrows():
        if r.dataset!='soybean' or r.split!='train' or r.get('containment',0)<.8: continue
        eligible=train[(train['plot']==r['plot'])&((pd.to_datetime(train.date)-pd.Timestamp(r.date)).abs().dt.days<=3)];
        if len(eligible): tiles.loc[i,'teacher_prob']=eligible.prob.mean()
    tiles.to_csv(root/'manifest_with_teacher.csv',index=False); torch.save(model.state_dict(),root/'teacher.pt')
if __name__=='__main__': main()
