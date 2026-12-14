"""Retrieve adaptive trees. All indices refer to the packaged corpus order."""
import json,numpy as np
from sklearn.decomposition import non_negative_factorization
from scipy.spatial.distance import cdist
from pathlib import Path
rng=np.random.default_rng(1208);names=list(json.load(open('provenance.json')))
x=np.load('groove-eval/training.npz')['x'];v=np.load('valid.npz')['x'][:192]
basis=np.load('basis.npy')
e=non_negative_factorization(np.vstack([x,v]),H=basis,n_components=32,update_H=False,init='custom',max_iter=500,random_state=77)[0]
dist=cdist(e,e).astype('f');N=len(x);sources=np.array(names);assert not any('/drummer8/' in n or '/drummer1/' in n for n in names)
def tree(a,b):
    used={names[i] for i in (a,b) if i<N};out=[]
    globalpos=dist[a,:N]/np.maximum(dist[a,:N]+dist[b,:N],1e-7)
    queue=[(a,b,0.,1.,0.,1.,1)]
    while queue:
        l,r,lo,hi,pl,pr,d=queue.pop(0)
        span=dist[l,r];dl=dist[l,:N];dr=dist[r,:N];balance=dl/np.maximum(dl+dr,1e-7)
        good=(balance>=.35)&(balance<=.65)&(np.maximum(dl,dr)<.9*span)&(globalpos>pl)&(globalpos<pr)
        if not good.any():continue
        candidates=np.flatnonzero(good);cost=np.maximum(dl[candidates],dr[candidates])+.5*np.abs(dl[candidates]-dr[candidates])
        j=next((int(candidates[k]) for k in np.argsort(cost,kind='stable') if names[candidates[k]] not in used),None)
        if j is None:continue
        used.add(names[j]);t=(lo+hi)/2;out.append([d,t,j])
        queue.extend([(l,j,lo,t,pl,globalpos[j],d+1),(j,r,t,hi,globalpos[j],pr,d+1)])
    return out
def generate(count,val):
    pairs=[];trees=[];attempts=0
    while len(trees)<count:
        ids=rng.choice(len(v) if val else N,2,replace=False);attempts+=1
        if not val and names[ids[0]]==names[ids[1]]:continue
        tr=tree(*(ids+N if val else ids))
        if tr:pairs.append(ids);trees.append(tr)
    return np.array(pairs),trees,attempts
def samples(ts,limits):
    # Half the probability mass goes to the root when deeper levels exist.
    values={}
    u=rng.random(len(ts));w=rng.random(len(ts))
    for limit in limits:
        res=[]
        for tr,quant,within in zip(ts,u,w):
            levels=sorted(set(d for d,t,j in tr if d<=limit))
            prob=np.exp2(-np.arange(len(levels),dtype=float));prob/=prob.sum()
            level=levels[np.searchsorted(np.cumsum(prob),quant)]
            candidates=[(t,j) for d,t,j in tr if d==level]
            res.append(candidates[int(within*len(candidates))])
        values[str(limit)]=np.array(res)
    return values
pairs,trees,attempts=generate(4000,False);vp,vt,va=generate(24,True)
depths=[1,2,6];s=samples(trees,depths);vs=samples(vt,[6])
np.savez_compressed('plan.npz',pairs=pairs.reshape(500,8,2),vp=vp,targets1=s['1'].reshape(500,8,2),targets2=s['2'].reshape(500,8,2),targets6=s['6'].reshape(500,8,2),validation=vs['6'],times=np.array([np.r_[0,(np.arange(4)+rng.random(4))/4,1] for _ in range(500)],np.float32))
report=dict(attempts=attempts,accepted=len(trees),counts=[sum(sum(d==i for d,_,_ in tr) for tr in trees) for i in range(1,7)],pairs_at_depth=[sum(any(d==i for d,_,_ in tr) for tr in trees) for i in range(1,7)],validation_pairs=vp.tolist(),sampled_depths={str(i):int(sum(round(t*2**i)%2==1 and abs(t*2**i-round(t*2**i))<1e-6 for t,j in s['6'])) for i in range(1,7)})
Path('coverage.json').write_text(json.dumps(report,indent=2));print(report)
