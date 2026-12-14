import csv,json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import euclidean

def features(events):
    grid=np.zeros((32,9,4))
    voices=[36,38,42,46,43,45,50,49,69]
    for step,voice,v,t in events:
        lane=voices.index(voice)
        if v>=grid[step,lane,1]:
            grid[step,lane]=[1,v,8*max(t,0),8*max(-t,0)]
    return grid.ravel()

def probes(events):
    ghost=[list(e) for e in events]
    free=next(i for i in range(32) if all(e[:2]!=[i,38] for e in ghost))
    return [events,ghost+[[free,38,.12,0]],[[s,n,v,0] for s,n,v,t in events],
            [[s,n,.65,t] for s,n,v,t in events],[[int((s+3)%32) if n==36 else s,n,v,t] for s,n,v,t in events]]

def report(name,vec):
    out=Path('results');out.mkdir(exist_ok=True)
    e=vec[:101];scale=euclidean(e[0],e[-1])
    if scale<1e-10:raise ValueError('Indistinguishable endpoints')
    jumps=np.linalg.norm(np.diff(e,axis=0),axis=1)/scale
    with (out/(name+'.csv')).open('w') as f:
        w=csv.writer(f);w.writerow(['percent','distance_A','distance_B','distance_from_previous'])
        for i,v in enumerate(e):w.writerow([i,euclidean(v,e[0])/scale,euclidean(v,e[-1])/scale,jumps[i-1] if i else 0])
    summary={'largest_step_ending_at':int(np.argmax(jumps)+1),'jump_49_to_50':round(float(jumps[49]),4),'rank_49_to_50_of_100':int(1+sum(jumps>jumps[49]))}
    for i,k in enumerate(['A','B']):
        group=vec[101+i*5:106+i*5]
        summary[k]=dict(zip(['ghost','quantize','flatten_velocity','shift_kicks'],[round(euclidean(group[0],v)/scale,4) for v in group[1:]]))
    print(name,json.dumps(summary));(out/(name+'.json')).write_text(json.dumps(summary,indent=2))

def examples():
    sweep=json.loads(Path('sweep.json').read_text());return sweep+probes(sweep[0])+probes(sweep[-1])

if __name__=='__main__':
    from sklearn.decomposition import PCA,NMF
    train=np.load('training.npz')['x'];x=np.array([features(v) for v in examples()],dtype=np.float32)
    for name,model in [('pca',PCA(32,svd_solver='randomized',random_state=7)),('nmf',NMF(32,init='nndsvda',random_state=7,max_iter=500))]:
        model.fit(train);report(name,model.transform(x))
