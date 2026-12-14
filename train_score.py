"""Train a score predictor using only recorded, interior graph landmarks."""
from pathlib import Path
import json, numpy as np, tensorflow as tf
tf.keras.utils.set_random_seed(1219)
rng=np.random.default_rng(1219)
x=np.load('groove-eval/training.npz')['x'].reshape(-1,32,9,4)
paths=[r for r in json.load(open('paths.json')) if r['graph']]
def features(xx):
 h,v,l,e=xx.transpose(4,0,1,2,3)
 out=[]
 for hits,velocity,offset in zip(h.transpose(1,0,2,3),v.transpose(1,0,2,3),(e-l).transpose(1,0,2,3)):
  out.extend(np.roll(hits,-i,axis=1) for i in [-4,-1,0,1,4])
  out.extend([velocity,offset,np.broadcast_to(hits.mean(1,keepdims=True),hits.shape)])
 phase=np.eye(16,dtype='f')[np.arange(32)%16]
 out.append(np.broadcast_to(phase,(len(xx),32,16)))
 return np.concatenate(out,-1)
def model():
 return tf.keras.Sequential([tf.keras.layers.Input((32,161)),tf.keras.layers.Dense(96,activation='relu'),tf.keras.layers.Dense(64,activation='relu'),tf.keras.layers.Dense(9)])
net=model();opt=tf.keras.optimizers.Adam(.001)
@tf.function(reduce_retracing=True)
def train(f,t,a,b,y):
 with tf.GradientTape() as tape:
  pred=tf.sigmoid(net(tf.concat([f,tf.broadcast_to(t,[tf.shape(f)[0],32,1])],-1)))
  # Quadratic endpoint constraints; the learned interior may introduce any voice.
  u=(1-t)**4;v=t**4
  score=u*a+v*b+(1-u-v)*pred
  loss=tf.reduce_mean(tf.keras.backend.binary_crossentropy(y,score))
 grad=tape.gradient(loss,net.trainable_variables);opt.apply_gradients(zip(grad,net.trainable_variables))
 return loss
if __name__=='__main__':
 import time
 start=time.monotonic()
 for n in range(1,1501):
  rs=[paths[i] for i in rng.integers(len(paths),size=48)]
  pairs=np.asarray([r['pair'] for r in rs]);land=np.array([r['graph'][rng.integers(len(r['graph']))] for r in rs]);t=land[:,0].astype('f')
  flip=rng.random(len(rs))<.5;pairs[flip]=pairs[flip,::-1];t[flip]=1-t[flip]
  xx=x[pairs];loss=train(features(xx),t[:,None,None],xx[:,0,:,:,0],xx[:,1,:,:,0],x[land[:,1].astype(int),:,:,0])
  if n%150==0:print(n,'/1500 loss',float(loss),'ETA',round((time.monotonic()-start)*(1500-n)/n),'s',flush=True)
 np.savez('planner.npz',*net.get_weights())
 np.concatenate([a.ravel() for a in net.get_weights()]).astype('<f4').tofile('planner.f32')
