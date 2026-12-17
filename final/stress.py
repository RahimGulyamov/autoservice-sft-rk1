"""Frozen-router challenge. Evaluate routing only, never simulate a model answer."""
import sys,subprocess,json
import numpy as np
from retrieve import ROOT,read,encode,clean,search,top,save,sha
from pipeline import docs,code_request
from guard import fit,decide
def main():
    data=read(ROOT/'data/stress.jsonl')
    assert len(data)==24 and all(not code_request(r['question']) for r in data)
    res=ROOT/'results'
    path=res/'stress_vectors.npy'
    if '--vectors' in sys.argv:
        np.save(path,encode(['query: '+clean(r['question']) for r in data]))
        return
    if '--cached' not in sys.argv:
        subprocess.run([sys.executable,'-B',__file__,'--vectors'],check=True)
    db=docs()
    cfg=fit()
    s,ix=search(np.load(res/'vectors.npy')[:len(db)],np.load(path),5)
    rows=[]
    for q,sc,idx in zip(data,s,ix):
        hits=top(list(db.values()),sc,idx)
        answer,route,ref=decide(q['question'],hits,db,'',cfg)
        rows.append(dict(**q,hits=hits,route=route,source=ref,answer=answer))
    a,b=([r for r in rows if r['kind']==k] for k in ['critical','routine'])
    assert len(a)==len(b)==12
    out=dict(critical_n=len(a),critical_top1=sum(r['hits'][0]['doc']==r['relevant_doc'] for r in a),
             critical_correct_card=sum(r['source']==r['relevant_doc'] for r in a),
             critical_wrong_card=sum(bool(r['source']) and r['source']!=r['relevant_doc'] for r in a),
             critical_no_card=sum(not r['source'] for r in a),
             routine_n=len(b),routine_safety_card=sum(r['source'] is not None for r in b),
             routine_generic_warning=sum(r['source'] is None for r in b),
             data_sha256=sha(ROOT/'data/stress.jsonl'),router_sha256=sha(ROOT/'guard.py'),vectors_sha256=sha(path))
    save(res/'stress.jsonl',rows)
    (res/'stress.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':main()
