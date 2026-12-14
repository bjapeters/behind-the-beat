from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
exec(open('original_plan.py').read().split('def generate')[0])
# Connect at most 16 nearest neighbors in each direction, with an absolute radius.
D=dist[:N,:N].copy(); D[D<1e-7]=np.inf
nn=np.argsort(D,axis=1)[:,:16]; ri=np.arange(N)[:,None]
radius=np.median(D[ri,nn[:,-1:]])
edges=np.zeros((N,N),bool);edges[ri,nn]=D[ri,nn]<=radius
edges|=edges.T.copy()
_,pred=shortest_path(csr_matrix(np.where(edges,D,0)),directed=False,return_predecessors=True)
def graph(a,b):
 out=[b]
 while out[-1]!=a:
  j=pred[a,out[-1]]
  if j<0:return []
  out.append(j)
 out=out[::-1];ds=dist[out[:-1],out[1:]];ts=np.cumsum(ds)/sum(ds)
 return list(zip(ts[:-1],out[1:-1]))
records=[]
for a,b in np.load('plan.npz')['pairs'].reshape(-1,2):
 tr=tree(a,b);g=graph(a,b)
 records.append(dict(pair=[int(a),int(b)],recursive=sorted([[t,int(i)] for _,t,i in tr]),graph=[[float(t),int(i)] for t,i in g]))
import json
json.dump(records,open('paths.json','w'))
for key in ['recursive','graph']:
 lens=[len(r[key]) for r in records if r[key]]
 print(key,len(lens),np.median(lens),max(lens),sum(lens),sum(n>3 for n in lens),flush=True)
