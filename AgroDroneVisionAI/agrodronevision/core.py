import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from skimage.segmentation import slic
from skimage.feature import local_binary_pattern
from scipy.ndimage import uniform_filter
from scipy.special import expit, logit

def indices(x, soybean):
    r,g,b,re,nir=x
    def div(a,b): return np.divide(a,b,out=np.zeros_like(a),where=np.abs(b)>1e-6)
    return np.stack([div(g-r,g+r-b),2*g-r-b,div(2*g-r-b,2*g+r+b)] if soybean else [div(nir-r,nir+r),div(nir-re,nir+re),div(r-b,nir)])

def features(x, soybean):
    vi=indices(x,soybean); gray=np.clip(x[:3].mean(0)*15,0,15).astype('uint8'); a=gray.astype('float32'); b=np.roll(a,1,axis=1); b[:,0]=a[:,0]; u=lambda z:uniform_filter(z,size=7)
    # Local horizontal co-occurrence moments and energy from quantized pair frequencies.
    ma,mb=u(a),u(b); va=np.maximum(u(a*a)-ma*ma,0); vb=np.maximum(u(b*b)-mb*mb,0)
    energy=np.zeros_like(a)
    for i in np.unique(gray):
        for j in np.unique(gray): energy+=u(((a==i)&(b==j)).astype('float32'))**2
    tex=np.stack([u((a-b)**2)/225,u(1/(1+(a-b)**2)),np.sqrt(energy), (u(a*b)-ma*mb)/np.sqrt(va*vb+1e-6),local_binary_pattern(gray,8,1,'uniform')/9])
    return np.concatenate([x,vi,tex]).astype('float32')

def pseudo_mask(x, activation, label, prior=None, segments=400):
    if not label: return np.zeros(x.shape[1:],np.float32)
    s=slic(x.transpose(1,2,0),n_segments=segments,compactness=10,sigma=1,start_label=0,channel_axis=-1,convert2lab=False)
    n=s.max()+1; counts=np.bincount(s.ravel()); means=lambda a:np.bincount(s.ravel(),weights=a.ravel())/counts
    p=np.clip(means(activation),.01,.99); p=expit(logit(p)+(0 if prior is None else .5*logit(np.clip(prior,.01,.99))))
    v=np.stack([means(a) for a in x],1); edges=np.concatenate([np.stack([s[:,:-1].ravel(),s[:,1:].ravel()],1),np.stack([s[:-1].ravel(),s[1:].ravel()],1)]); edges=np.unique(np.sort(edges,axis=1),axis=0); edges=edges[edges[:,0]!=edges[:,1]]; i,j=edges.T; w=np.exp(-((v[i]-v[j])**2).sum(1)/.1); degree=np.bincount(np.r_[i,j],weights=np.r_[w,w],minlength=n)
    q=p.copy()
    for _ in range(5):
        msg=np.bincount(np.r_[i,j],weights=np.r_[w*(2*q[j]-1),w*(2*q[i]-1)],minlength=n); q=expit(logit(p)+2*msg/np.maximum(degree,1e-6))
    return np.where(q[s]>=.7,1,np.where(q[s]<=.3,0,-1)).astype('float32')

class Block(nn.Sequential):
    def __init__(self,a,b,stride=1): super().__init__(nn.Conv2d(a,b,3,stride,1),nn.GroupNorm(4,b),nn.GELU())
class CropHealthNet(nn.Module):
    def __init__(self,width=32,transformer=True,texture=True,vi=True,adain=True):
        super().__init__(); self.texture=texture; self.vi=vi; self.adain=adain; self.stems=nn.ModuleList([Block(c,width,2) for c in [5,3,5]]); self.mask=nn.Linear(5,width); self.fuse=Block(width*3,width*2,2); self.deep=Block(width*2,width*4,2); self.attn=nn.MultiheadAttention(width,4,batch_first=True); self.trans=nn.TransformerEncoder(nn.TransformerEncoderLayer(width*4,4,width*8,.2,batch_first=True,norm_first=True),2) if transformer else nn.Identity(); self.up=Block(width*6,width*2); self.seg=nn.Conv2d(width*2,1,1); self.cls=nn.Linear(width*4,2); self.ord=nn.Linear(width*4,3); self.drop=nn.Dropout(.2); self.register_buffer('healthy',torch.zeros(width*4)); self.register_buffer('style_mean',torch.zeros(1,width*4,1,1)); self.register_buffer('style_std',torch.ones(1,width*4,1,1))
    def forward(self,x,mask):
        a,b,c=[m(z) for m,z in zip(self.stems,torch.split(x,[5,3,5],1))]; a=a+self.mask(mask)[:,:,None,None]; b=b if self.vi else b*0; c=c if self.texture else c*0
        pool=lambda z:F.adaptive_avg_pool2d(z,(8,8)).flatten(2).transpose(1,2)
        if self.texture: a=a+F.interpolate(self.attn(pool(a),pool(c),pool(c),need_weights=False)[0].transpose(1,2).reshape(a.shape[0],a.shape[1],8,8),a.shape[-2:],mode='bilinear',align_corners=False)
        low=self.fuse(torch.cat([a,b,c],1)); high=self.deep(low)
        if self.adain:
            mean=high.mean((2,3),keepdim=True); std=high.var((2,3),unbiased=False,keepdim=True).add(1e-5).sqrt()
            if self.training:
                with torch.no_grad(): self.style_mean.lerp_(mean.detach().mean(0,keepdim=True),.05); self.style_std.lerp_(std.detach().mean(0,keepdim=True),.05)
            high=(high-mean)/std*self.style_std.clone()+self.style_mean.clone()
        t=F.adaptive_avg_pool2d(high,(8,8)); t=self.trans(t.flatten(2).transpose(1,2)).transpose(1,2).reshape_as(t); high=high+F.interpolate(t,high.shape[-2:],mode='bilinear',align_corners=False); z=high.mean((2,3)); d=self.drop(z); o=self.ord(d); o=torch.cat([o[:,:1],o[:,:1]-F.softplus(o[:,1:]).cumsum(1)],1); seg=self.seg(self.up(torch.cat([low,F.interpolate(high,low.shape[-2:],mode='bilinear',align_corners=False)],1))); return {'seg':F.interpolate(seg,x.shape[-2:],mode='bilinear',align_corners=False)[:,0], 'cls':self.cls(d),'ordinal':o,'embedding':z,'anomaly':(z-self.healthy.clone()).norm(dim=1)}

def loss(model,out,y,m,severity,q,other=None):
    ce=F.cross_entropy(out['cls'],y,reduction='none'); total=((1-ce.neg().exp())**2*ce).mean(); valid=m>=0; p=out['seg'].sigmoid(); target=m.clamp(0,1)
    if valid.any():
        pv,tv=p[valid],target[valid]; b=F.binary_cross_entropy_with_logits(out['seg'][valid],tv,reduction='none'); total+=1-(2*(pv*tv).sum()+1)/(pv.sum()+tv.sum()+1)+((1-b.neg().exp())**2*b).mean()
    ok=severity>=0
    if ok.any(): total+=.5*F.binary_cross_entropy_with_logits(out['ordinal'][ok],(severity[ok,None]>torch.arange(3,device=y.device)).float())
    healthy=y==0
    if healthy.any():
        total+=.2*out['anomaly'][healthy].square().mean()/out['embedding'].shape[1]
        with torch.no_grad(): model.healthy.lerp_(out['embedding'][healthy].detach().mean(0),.05)
    ok=q>=0
    if ok.any(): total+=.5*16*F.kl_div(F.log_softmax(out['cls'][ok]/4,1),torch.stack([1-q[ok].float(),q[ok].float()],1),reduction='batchmean')
    if other is not None: total+=.3*F.mse_loss(out['cls'].softmax(1),other['cls'].softmax(1))
    return total
