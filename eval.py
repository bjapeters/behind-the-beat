from pathlib import Path
import sys,json,numpy as np
exec(compile(Path('train.py').read_text().split('variables=enc+mu')[0], str(Path('train.py').resolve()), 'exec'))
model=Path(sys.argv[2]); weights=np.load(model/'encoder.npz')
for w,arr in zip(enc+mu,weights.values()):w.assign(arr)
raw=np.fromfile(model/'transfer.f32','<f4');k=512
for w in dec:
 n=int(np.prod(w.shape));w.assign(raw[k:k+n].reshape(w.shape));k+=n
rows=[]
graph_trees=json.load(open('validation_graph.json'))
trees=json.load(open('validation_trees.json'))
for ix,xx in enumerate([ref]+list(v[np.load('plan.npz')['vp']])):
 t=np.linspace(0,1,101,dtype='f')[:,None];a,b=(encode(xx)@mu[0]+mu[1]).numpy()
 angle=np.arccos(np.clip(a@b/(np.linalg.norm(a)*np.linalg.norm(b)),-.99999,.99999))
 z=(np.sin((1-t)*angle)*a+np.sin(t*angle)*b)/np.sin(angle)
 _,p,vel,o=decode(z,(1-t[:,:,None])*xx[0,:,:,0]+t[:,:,None]*xx[1,:,:,0]).numpy().transpose(3,0,1,2)
 emb=embedding(np.stack([p,p*vel,p*np.maximum(-o,0),p*np.maximum(o,0)],-1)).numpy()
 anchors=embedding(xx).numpy();da,db=[np.linalg.norm(emb-u,axis=1) for u in anchors]
 prog=da/(da+db+1e-6);h,b=xx[:,:,:,0];m=h*(1-b);n=b*(1-h)
 dep=((1-p)*m).sum((1,2))/max(m.sum(),1);arr=(p*n).sum((1,2))/max(n.sum(),1)
 rows.append(dict(arrival=arr.tolist(),departure=dep.tolist(),nmf=prog.tolist(),hit_mae=float(np.mean([np.abs(q-t[:,0]).mean() for q,num in [(arr,n.sum()),(dep,m.sum())] if num])),max_flips=int(np.abs(np.diff(p,axis=0)).sum((1,2)).max())))
 rows[-1]['outside_union']=int((p*(1-h)*(1-b)).sum(axis=(1,2)).max())
 for tag,table in [('tree',trees),('graph',graph_trees)]:
  if not ix or not table[ix-1]:continue
  tr=table[ix-1];ts=np.array([e[1] for e in tr],dtype='f')[:,None]
  za,zb=(encode(xx)@mu[0]+mu[1]).numpy()
  zs=(np.sin((1-ts)*angle)*za+np.sin(ts*angle)*zb)/np.sin(angle)
  pred=decode(zs,(1-ts[:,:,None])*xx[0,:,:,0]+ts[:,:,None]*xx[1,:,:,0]).numpy()[...,1]
  targets=x[[e[2] for e in tr],:,:,0];outside=(1-h)*(1-b)
  rows[-1][tag+'_landmark_f1']=float(np.mean(2*(pred*targets).sum((1,2))/np.maximum((pred+targets).sum((1,2)),1)))
  # Only count sweep steps strictly between recorded landmarks.
  boundaries=np.r_[0,ts[:,0],1]
  between=~np.any((boundaries[:,None]>=t[:-1,0]) & (boundaries[:,None]<=t[1:,0]),axis=0)
  diffs=np.abs(np.diff(p,axis=0)).sum((1,2))
  rows[-1][tag+'_between_max']=int(diffs[between].max()) if between.any() else None
  rows[-1][tag+'_target_events']=int((targets*outside).sum())
  rows[-1][tag+'_recovered']=int((pred*targets*outside).sum())
Path(sys.argv[3]).write_text(json.dumps(rows))
