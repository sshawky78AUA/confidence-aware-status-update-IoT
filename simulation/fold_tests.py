"""Paired comparisons on the five fold means (runs on a fold share chips). Usage, from the repo root: python3 simulation/fold_tests.py"""
import json,numpy as np
from scipy import stats
R='simulation/results/'
def f(x): return np.array(x).reshape(5,4).mean(1)
def cmp(d,k,b='cadpp'):
    c,o=np.array(d[b]['runs']),np.array(d[k]['runs']); r=f((c-o)/o); h=stats.t.ppf(.975,4)*r.std(ddof=1)/5**.5
    return 100*r.mean(),100*h,stats.ttest_rel(f(c),f(o)).pvalue,int((f(c)<f(o)).sum())
if __name__=='__main__':
    for n in ['budget','acc','block','payload']:
        d=json.load(open(R+n+'.json'))
        for B in d:
            print(n,B,'|',' '.join('%s %+.1f±%.1f p=%.2g(%.2g) %d/5;'%(k,*cmp(d[B],k)[:3],d[B][k]['p_t'],cmp(d[B],k)[3]) for k in ['zakeri','gan','pehl','basn','cadpp_blind','cadpp_label'] if k in d[B]))
    d=json.load(open(R+'budget.json'))
    for B in ['0.00025','0.002']:
        for k in ['cadpp','zakeri','gan','pehl','basn','cadpp_blind','cadpp_label']:
            r=f(d[B][k]['runs']); print(B,k,'%.3f ± %.3f'%(r.mean(),stats.t.ppf(.975,4)*r.std(ddof=1)/5**.5))
    r=f(d['0.01']['oracle']['runs']); print('genie %.3f ± %.3f'%(r.mean(),stats.t.ppf(.975,4)*r.std(ddof=1)/5**.5))
