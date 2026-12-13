"""11/27 scene clustering of the 696 test pairs (restored on 12/11 from the command that was run inline on 11/27; the code
below is that command verbatim, wrapped in a file). Writes f5_scenes.json.

Membership: each pair's EO and IR ResNet18 features (f2_embed.npz, from f2_scene_embed.py) are concatenated and divided by
sqrt(2); pairs whose cosine similarity is >= 0.95 are linked, and the connected components are the scenes (44 for the
test set). Only 'id' and 'members' are used by the rules (stripe-type hotspot rule and the 32-module-scene crack reason).
The other fields are descriptive counts written for inspection (crack_pub is a list of 10 frames counted per scene);
they do not affect the clustering.
Usage (in this folder): python -B f5_scenes.py [output.json]   (default f5_scenes.json)"""
import json, sys, numpy as np, collections
from pathlib import Path
OUT = sys.argv[1] if len(sys.argv) > 1 else 'f5_scenes.json'
z=np.load('f2_embed.npz'); N,S,M,F=z['names'],z['split'],z['mod'],z['feat']
cat={r['s']:r for r in json.load(open('f1_catalog.json'))}; nn={o['s']:o for o in json.load(open('f2_nn.json'))}
e={n:f for n,s,m,f in zip(N,S,M,F) if s=='test' and m=='EO'}; i={n:f for n,s,m,f in zip(N,S,M,F) if s=='test' and m=='IR'}
names=sorted(e); X=np.concatenate([np.stack([e[n] for n in names]),np.stack([i[n] for n in names])],1)/np.sqrt(2)
sim=X@X.T; np.fill_diagonal(sim,-1)
def comps(th):
    par=list(range(len(names)))
    def f(a):
        while par[a]!=a: par[a]=par[par[a]]; a=par[a]
        return a
    for a in range(len(names)):
        for b in np.where(sim[a]>=th)[0]:
            ra,rb=f(a),f(int(b))
            if ra!=rb: par[ra]=rb
    C=collections.defaultdict(list)
    for a in range(len(names)): C[f(a)].append(names[a])
    return sorted(C.values(),key=len,reverse=True)
crack_pub={'test_027','test_133','test_162','test_297','test_315','test_471','test_163','test_279','test_363','test_519'}
close15={s for s in names if cat[s]['cE']>0 and cat[s]['nI']<=16}
rows=json.load(open('e131_gray_hot_cats.json')); other116={Path(k).stem for c,k,j,st,fl in rows if c=='other'}; stripe={Path(k).stem for c,k,j,st,fl in rows if c=='stripe'}
for th in (0.95,):
    C=comps(th); print('threshold',th,'components',len(C),'sizes',[len(c) for c in C[:25]])
    out=[]
    for ci,c in enumerate(C):
        ps=sum(cat[s]['pseudo'] for s in c); dense=sum((not cat[s]['pseudo']) and cat[s]['nI']>=60 for s in c)
        out.append(dict(id=ci,n=len(c),pseudo=ps,dense=dense,close15=len(close15&set(c)),crackpub=len(crack_pub&set(c)),
          other=len(other116&set(c)),stripe=len(stripe&set(c)),nI=int(np.median([cat[s]['nI'] for s in c])),
          eo_g=dict(collections.Counter(nn[s]['eo_g'] for s in c).most_common(2)),ir_g=dict(collections.Counter(nn[s]['ir_g'] for s in c).most_common(2)),
          hot=sum(cat[s]['hI'] for s in c),crack=sum(cat[s]['cE'] for s in c),members=c))
    json.dump(out,open(OUT,'w'))
    for o in out[:40]: print({k:v for k,v in o.items() if k!='members'})
