from pathlib import Path
exec(Path('paths.py').read_text().split('records=[]')[0])
from scipy.sparse.csgraph import dijkstra
routes=[]
for a,b in np.load('plan.npz')['vp']+N:
 mat=np.zeros((N+2,N+2),np.float32);mat[:N,:N]=np.where(edges,D,0)
 for k,j in enumerate((a,b)):
  ids=np.argsort(dist[j,:N])[:16];ids=ids[(dist[j,ids]>1e-7)&(dist[j,ids]<=radius)]
  mat[N+k,ids]=mat[ids,N+k]=dist[j,ids]
 if 0<dist[a,b]<=radius:mat[N,N+1]=mat[N+1,N]=dist[a,b]
 ds,pr=dijkstra(csr_matrix(mat),directed=False,indices=N,return_predecessors=True)
 if not np.isfinite(ds[-1]):routes.append([]);continue
 seq=[N+1]
 while seq[-1]!=N:seq.append(pr[seq[-1]])
 routes.append([[0,float(ds[k]/ds[-1]),int(k)] for k in seq[-2:0:-1]])
Path('validation_graph.json').write_text(json.dumps(routes));print('routable with interior',sum(bool(r) for r in routes))
