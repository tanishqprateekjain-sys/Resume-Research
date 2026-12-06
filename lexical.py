"""Secondary keyword check. Vocabulary and weights use only original CVs and postings."""
from collections import Counter
from math import log
import re,numpy as np
from analyze import read,write
def compare(data):
    allvers=read(data/'resume_versions.csv')
    groups={x['Resume_ID']:x['baseline_group'] for x in read(data/'baseline_groups.csv')}
    before={r['Resume_ID']:r['text'] for r in allvers if r['Version']=='Original'}
    after={**before,**{r['Resume_ID']:r['text'] for r in allvers if r['Version']=='AI_Polished'}}
    jobs=[r['scored_text'] for r in read(data/'job_postings.csv')]
    def tokens(t):return re.findall(r'(?u)\b\w\w+\b',t.casefold())
    corpus=[*before.values(),*jobs]
    df=Counter(t for doc in corpus for t in set(tokens(doc)));terms=sorted(df)
    weights=np.array([1+log((1+len(corpus))/(1+df[t])) for t in terms])
    def embed(doc):
        cnt=Counter(tokens(doc))
        v=np.array([cnt[t] for t in terms])*weights
        return v/np.linalg.norm(v)
    mat=np.stack([embed(t) for t in jobs])
    delta=[]
    for k in before:
        a=100*(mat@embed(after[k]));b=100*(mat@embed(before[k]))
        delta.append(dict(Resume_ID=k,group=groups[k],before=b.mean(),after=a.mean(),change=(a-b).mean()))
    write(data/'keyword_check.csv',delta)
    print({g:np.mean([d['change'] for d in delta if d['group']==g]) for g in groups.values()})
if __name__=='__main__':
    from pathlib import Path
    compare(Path(__file__).resolve().parent/'data')

