from collections import Counter
from pathlib import Path
import csv, json, numpy as np, hashlib
from scorer import Scorer
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run(data,modeldir,edits):
    original=read(data/'originals.csv')
    jobs=read(data/'job_postings.csv')
    ids=[r['Resume_ID'] for r in original]
    texts=[r['Original'] for r in original]
    jobtexts=[r['scored_text'] for r in jobs]
    assert len(set(ids))==len(set(texts))==30 and len(jobs)==5
    enc=Scorer(modeldir); base=enc.score(texts,jobtexts)
    # Use unrounded five-posting means. Break exact ties by stable CV identifier.
    order=sorted(range(30),key=lambda i:(-float(base[i].mean()),ids[i]))
    groups={ids[i]:['Top','Middle','Bottom'][n//10] for n,i in enumerate(order)}
    frozen={r['Resume_ID']:r['baseline_group'] for r in read(data/'baseline_groups.csv')}
    assert groups==frozen and Counter(groups.values())=={'Top':10,'Middle':10,'Bottom':10}
    assert len(edits)==20 and {e[0] for e in edits}=={r for r in ids if groups[r]!='Top'}
    versions=[dict(Resume_ID=i,Version='Original',text=t) for i,t in zip(ids,texts)]
    variants=texts.copy();audit=[]
    for rid,first,last,new in edits:
        i=ids.index(rid);ls=texts[i].splitlines();old='\n'.join(ls[first:last+1])
        assert old and old!=new and texts[i].count(old)==1
        variants[i]=texts[i].replace(old,new,1)
        audit.append(dict(Resume_ID=rid,target_JD='J1',original_passage=old,rewritten_passage=new))
        versions.append(dict(Resume_ID=rid,Version='AI_Polished',text=variants[i]))
    # A genuine second run including the ten untouched comparison resumes.
    after=enc.score(variants,jobtexts)
    assert len(set(v['text'] for v in versions))==50
    top=[i for i,r in enumerate(ids) if groups[r]=='Top'];assert np.allclose(base[top],after[top],atol=1e-5)
    second=sorted(range(30),key=lambda i:(-float(after[i].mean()),ids[i]))
    scores=[]; comparisons=[]; summaries=[];byjob=[];gaps=[]
    for i,rid in enumerate(ids):
        comparisons.append(dict(Resume_ID=rid,baseline_group=groups[rid],rank_before=order.index(i)+1,rank_after=second.index(i)+1,mean_before=float(base[i].mean()),mean_after=float(after[i].mean()),change=float((after[i]-base[i]).mean())))
        for arr,v in [(base,'Original'),(after,'AI_Polished')]:
            if v=='AI_Polished' and groups[rid]=='Top':continue
            for j,job in enumerate(jobs):
                scores.append(dict(Resume_ID=rid,baseline_group=groups[rid],version=v,JD_ID=job['JD_ID'],match_score=float(arr[i,j])))
    assert len(scores)==250 and len(set((r['Resume_ID'],r['version'],r['JD_ID']) for r in scores))==250
    rng=np.random.default_rng(20261206)
    for group in ['Top','Middle','Bottom']:
        idx=[i for i,r in enumerate(ids) if groups[r]==group]
        b=base[idx].astype(float);a=after[idx].astype(float)
        before=b.mean(axis=1);post=a.mean(axis=1);d=post-before
        boot=rng.integers(0,len(idx),size=(20000,len(idx)))
        ci=lambda v:tuple(float(x) for x in np.percentile(v[boot].mean(axis=1),[2.5,97.5]))
        lo,hi=ci(d); blo,bhi=ci(before);alo,ahi=ci(post)
        summaries.append(dict(group=group,n=len(idx),before=before.mean(),after=post.mean(),change=d.mean(),change_lo=lo,change_hi=hi,before_lo=blo,before_hi=bhi,after_lo=alo,after_hi=ahi,up=int((d>0.00001).sum()),down=int((d< -0.00001).sum()),target_change=(a[:,0]-b[:,0]).mean(),other_four_change=(a[:,1:]-b[:,1:]).mean()))
        for j,job in enumerate(jobs):
            byjob.append(dict(group=group,JD_ID=job['JD_ID'],employer=job['employer'],before=b[:,j].mean(),after=a[:,j].mean(),change=(a[:,j]-b[:,j]).mean()))
    top=summaries[0]
    for row in summaries[1:]:
        b=top['before']-row['before'];a=top['after']-row['after']
        gaps.append(dict(comparison='Top minus '+row['group'],before=b,after=a,points_closed=b-a,percent_closed=100*(b-a)/b))
    for file,rs in [('resume_versions.csv',versions),('rewrite_audit.csv',audit),('scores.csv',scores),('candidate_results.csv',comparisons),('group_results.csv',summaries),('job_results.csv',byjob),('gap_results.csv',gaps)]:
        write(data/file,rs)
    return summaries,gaps
if __name__=='__main__':
    w=Path(__file__).resolve().parent
    print(run(w/'data',w/'model',json.loads((w/'edits.json').read_text(encoding='utf8'))))

