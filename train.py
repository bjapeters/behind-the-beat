import json,sys,time
from pathlib import Path
import numpy as np
import tensorflow as tf
mode=sys.argv[1]; folder=Path(mode);folder.mkdir(exist_ok=True)
coefficient=.10
assert mode in ('single','recursive','graph')
r=tf.train.load_checkpoint('groovae_2bar_hits_control/model.ckpt-30000')
def layer(p):return [tf.Variable(r.get_tensor(p+'/'+k)) for k in ('kernel','bias')]
enc=sum((layer('encoder/cell_0/bidirectional_rnn/'+d+'/multi_rnn_cell/cell_0/lstm_cell') for d in ('fw','bw')),[])
mu=layer('encoder/mu')
dec=sum((layer('decoder/'+k) for k in ('z_to_initial_state','multi_rnn_cell/cell_0/lstm_cell','multi_rnn_cell/cell_1/lstm_cell','output_projection')),[])
def cell(x,c,h,w,b):
 i,j,f,o=tf.split(tf.concat([x,h],1)@w+b,4,axis=1)
 c=tf.sigmoid(f+1)*c+tf.sigmoid(i)*tf.tanh(j)
 return c,tf.sigmoid(o)*tf.tanh(c)
@tf.function(reduce_retracing=True)
def encode(x):
 h,v,late,early=tf.unstack(x,axis=-1)
 data=tf.concat([h,v,early-late,h],-1)
 hidden=[]
 for rev in range(2):
  c=q=tf.zeros([tf.shape(x)[0],512])
  for s in tf.range(32):
   c,q=cell(data[:,31-s if rev else s],c,q,*enc[2*rev:2*rev+2])
  hidden.append(q)
 return tf.concat(hidden,axis=1)
def get_z(x,cached):
 h=encode(tf.reshape(x,[-1,32,9,4]))
 return tf.reshape(h@mu[0]+mu[1],[-1,2,256])
basis=tf.constant(np.load('basis.npy'));gram=basis@tf.transpose(basis);rate=1/np.linalg.norm(gram.numpy(),2)
def embedding(x):
 rhs=tf.reshape(x,[-1,1152])@tf.transpose(basis);h=y=tf.zeros_like(rhs)
 for i in range(24):
  n=tf.nn.relu(y+rate*(rhs-y@gram));y=n+i/(i+3)*(n-h);h=n
 return h
@tf.function(reduce_retracing=True)
def decode(z,score):
 c,h,k,g=tf.split(tf.tanh(z@dec[0]+dec[1]),4,axis=-1)
 prev=tf.zeros([tf.shape(z)[0],27]);out=tf.TensorArray(tf.float32,32)
 for s in tf.range(32):
  c,h=cell(tf.concat([prev,z,score[:,s]],1),c,h,*dec[2:4]);k,g=cell(h,k,g,*dec[4:6])
  l,v,o=tf.split(g@dec[6]+dec[7],3,1);v=tf.sigmoid(v);o=tf.tanh(o);soft=tf.sigmoid(2*l)
  hit=soft+tf.stop_gradient(tf.cast(l>=0,tf.float32)-soft)
  prev=tf.concat([hit,v,o],1);out=out.write(s,tf.stack([l,hit,v,o],-1))
 return tf.transpose(out.stack(),[1,0,2,3])
def distance(x):return tf.sqrt(tf.reduce_sum(x*x,axis=-1)+1e-8)
def loss(x,h,t,position):
 z=get_z(x,h);a,b=z[:,:1],z[:,1:];times=t;w=times[:,:,None]
 angle=tf.acos(tf.clip_by_value(tf.reduce_sum(tf.math.l2_normalize(a,-1)*tf.math.l2_normalize(b,-1),-1,keepdims=True),-.99999,.99999))
 zz=(tf.sin((1-w)*angle)*a+tf.sin(w*angle)*b)/tf.sin(angle)
 w=times[:,:,None,None];score=(1-w)*x[:,:1,:,:,0]+w*x[:,1:,:,:,0]
 y=decode(tf.reshape(zz,[-1,256]),tf.reshape(score,[-1,32,9]));l,p,v,o=tf.unstack(y,axis=-1)
 emb=tf.reshape(embedding(tf.stack([p,p*v,p*tf.nn.relu(-o),p*tf.nn.relu(o)],-1)),[tf.shape(x)[0],-1,32])

 anchors=tf.reshape(embedding(x),[-1,2,32]);da=distance(emb-anchors[:,:1]);db=distance(emb-anchors[:,1:]);prog=da/(da+db+1e-6)
 jumps=distance(emb[:,1:]-emb[:,:-1])/tf.maximum(distance(anchors[:,0]-anchors[:,1]),.01)[:,None]
 all_y=tf.reshape(y,[-1,tf.shape(t)[1],32,9,4]);yy=all_y;ep=tf.gather(yy,[0,tf.shape(t)[1]-1],axis=1)
 logits,hits,vel,off=tf.unstack(ep,axis=-1);hit,vt,late,early=tf.unstack(x,axis=-1)
 rec=tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=hit,logits=logits))+tf.reduce_sum(hit*((vel-vt)**2+(off-early+late)**2))/tf.maximum(tf.reduce_sum(hit),1.)
 f1=2*tf.reduce_sum(hits*hit)/tf.maximum(tf.reduce_sum(hits+hit),1.)
 err=tf.reduce_mean((prog-t)**2);pp=yy[...,1]
 flicker=tf.reduce_mean(tf.reduce_sum(tf.abs(pp[:,1:]-pp[:,:-1]),axis=1)-tf.abs(pp[:,-1]-pp[:,0]))
 # Independently track arrivals and departures. One-hit resolution and a
 # 12 percentage point deadband allow coordinated changes within a phrase.
 a_hits,b_hits=hit[:,0],hit[:,1]
 def progress_band(mask,played):
  count=tf.reduce_sum(mask,axis=[1,2])[:,None]
  fraction=tf.math.divide_no_nan(tf.reduce_sum(mask[:,None]*played,axis=[2,3]),count)
  allowance=.12+tf.math.divide_no_nan(.5,count)
  excess=tf.nn.relu(tf.abs(fraction-t)-allowance)
  return tf.math.divide_no_nan(tf.reduce_sum(tf.where(count>0,excess,0.)),tf.reduce_sum(tf.cast(count>0,tf.float32))*tf.cast(tf.shape(t)[1],tf.float32))
 hit_progress=.5*(progress_band(a_hits*(1-b_hits),1-pp)+progress_band(b_hits*(1-a_hits),pp))
 total=1.0*hit_progress+rec+err+tf.reduce_mean(tf.nn.relu(prog[:,:-1]-prog[:,1:]))+.5*tf.reduce_mean(tf.nn.relu(jumps-2*(t[:,1:]-t[:,:-1]))**2)+.1*flicker
 midpoint=all_y[:,1:-1]
 ml,mp,mv,mo=tf.unstack(midpoint,axis=-1)
 mh,mt,late,early=tf.unstack(h,axis=-1)
 # Normalize each recorded target, then average landmarks and pairs.
 ce=tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=mh,logits=ml),axis=[2,3])
 expression=tf.reduce_sum(mh*((mv-mt)**2+(mo-early+late)**2),axis=[2,3])/tf.maximum(tf.reduce_sum(mh,axis=[2,3]),1.)
 midloss=tf.reduce_mean(ce+expression)
 midf1=2*tf.reduce_sum(mp*mh)/tf.maximum(tf.reduce_sum(mp+mh),1.)
 return total+coefficient*midloss,err,tf.reduce_mean(tf.reduce_max(jumps,axis=1)),f1,midloss,midf1
def load(path):return np.load(path)['x'].reshape(-1,32,9,4)
x=load('groove-eval/training.npz');v=load('valid.npz')[:192]
ref=np.zeros((2,32,9,4),np.float32)
for j,src in enumerate(json.load(open('patch/sources.json'))):
 for s,d,n,vel,t in src['rows']:ref[j,s,d]=[1,vel/127,8*max(t,0),8*max(-t,0)]
np.testing.assert_allclose((encode(ref)@mu[0]+mu[1]).numpy(),np.load('original_reference_vectors.npy'),atol=.0001)
def export():
 z=(encode(ref)@mu[0]+mu[1]).numpy()
 with open(folder/'transfer.f32','wb') as f:
  for a in [z]+[v.numpy() for v in dec]:a.astype('<f4').tofile(f)
 np.savez_compressed(folder/'encoder.npz',**{k.name.split(':')[0]+'_'+str(i):k.numpy() for i,k in enumerate(enc+mu)})
variables=enc+mu
opt=tf.keras.optimizers.Adam(2e-5);eo=tf.keras.optimizers.Adam(5e-6)
@tf.function(reduce_retracing=True)
def step(x,h,t,position):
 with tf.GradientTape() as tape:vals=loss(x,h,t,position)
 g=tape.gradient(vals[0],dec+variables);g,_=tf.clip_by_global_norm(g,1.);opt.apply_gradients(zip(g[:len(dec)],dec))
 if variables:eo.apply_gradients(zip(g[len(dec):],variables))
 return vals
records=[r for r in json.load(open('paths.json')) if r[mode]]
# Bucket by landmark count so every supervised position is a real recording.
rng=np.random.default_rng(1211)
ids=np.concatenate([rng.permutation(len(records)) for _ in range(4000//len(records)+1)])[:4000]
groups={}
for i in ids:groups.setdefault(len(records[i][mode]),[]).append(i)
batches=[group[j:j+8] for group in groups.values() for j in range(0,len(group),8)]
rng.shuffle(batches);start=time.monotonic()
for n,indices in enumerate(batches,1):
 rows=[records[i] for i in indices];g=np.asarray([r[mode] for r in rows])
 t=np.pad(g[:,:,0],((0,0),(1,1))).astype('float32');t[:,-1]=1
 vals=step(x[[r['pair'] for r in rows]],x[g[:,:,1].astype(int)],t,t)
 if n%25==0 or n==len(batches):
  print(mode,n,'/',len(batches),'loss',float(vals[0]),'ETA seconds',round((time.monotonic()-start)*(len(batches)-n)/n),flush=True)
export()
