import sys, random, csv, networkx as nx
# Put this file in synthetic/experiments/ of the DACS repository and run it there.
import os; here=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[os.path.dirname(here), here]
from dacs import gen_graph, seed_for, source_maxdeg, run_heuristics, solve_mvcrs
from mip_models import solve_model
F=['cls','n','s','w','v0','deg','hubdeg','opt','cost','k','time','rho','hub_in_opt','hubonly_cost','H1','H2','H3','H4','H5']
o=csv.DictWriter(open('random_source_results.csv','w'),F); o.writeheader()
from dacs import simulate_damage
for cls in ['RGG','ER','BA','WS']:
  for n in [60,100,200]:
    for s in range(30):
      G=gen_graph(cls,n,6,seed_for('6.5',n,s)); hub=source_maxdeg(G)
      v0=random.Random(f'rand|{cls}|{n}|{s}').choice(sorted(G))
      for w in [1.5,3.0,10.0]:
        r=solve_model(G,v0,w,'static',600)
        h=run_heuristics(G,v0,w,betweenness_k=min(len(G),200))
        hc=None if hub==v0 else w+len(simulate_damage(G,v0,[hub]))
        row=dict(cls=cls,n=n,s=s,w=w,v0=v0,deg=G.degree(v0),hubdeg=G.degree(hub),opt=r['optimal'],cost=r['cost'],k=r['k'],time=r['total_time'],
          rho=solve_mvcrs(G,v0,w)['cost']/r['cost'],hub_in_opt=(hub in r['placement']),hubonly_cost=hc)
        for m in ['H1','H2','H3','H4','H5']: row[m]=h[m]['cost']/r['cost']-1
        o.writerow(row)
print('DONE')
