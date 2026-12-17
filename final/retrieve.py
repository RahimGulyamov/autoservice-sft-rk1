"""Rebuild passage/query vectors in an isolated process, then exact FAISS search."""
import os, re, sys, subprocess, json, hashlib, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
E5='intfloat/multilingual-e5-small'
REV='614241f622f53c4eeff9890bdc4f31cfecc418b3'
def read(p):
    return [json.loads(l) for l in Path(p).read_text(encoding='utf8').splitlines() if l.strip()]
def save(p,rows):
    Path(p).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dataset():
    return read(ROOT/'data/corpus.jsonl'),sum((read(ROOT/f'data/{s}.jsonl') for s in ('dev','test','regression')),[])
def clean(s):
    return re.sub(r'\s*(?:какой|подскажите) код услуги.*$', '',s,flags=re.I).strip() or s.strip()
def encode(texts):
    import torch
    from transformers import AutoTokenizer,AutoModel
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    tok=AutoTokenizer.from_pretrained(E5,revision=REV)
    model=AutoModel.from_pretrained(E5,revision=REV).eval()
    chunks=[]
    with torch.inference_mode():
        for a in range(0,len(texts),16):
            b=tok(texts[a:a+16],return_tensors='pt',max_length=512,padding=True,truncation=True)
            mask=b['attention_mask'].unsqueeze(-1)
            v=(model(**b).last_hidden_state*mask).sum(1)/mask.sum(1)
            chunks.append(torch.nn.functional.normalize(v,p=2,dim=1).numpy())
    return np.concatenate(chunks).astype('float32')
def texts(docs,questions):
    return ['passage: '+d['title']+'. '+d['text'] for d in docs]+['query: '+clean(r['question']) for r in questions]
def search(x,y,k):
    import faiss
    faiss.omp_set_num_threads(1)
    idx=faiss.IndexFlatIP(x.shape[1])
    idx.add(np.ascontiguousarray(x,dtype='float32'))
    return idx.search(np.ascontiguousarray(y,dtype='float32'),k)
def top(docs,scores,indices):
    return [dict(doc=docs[int(i)]['id'],score=round(float(v),7)) for v,i in zip(scores,indices)]
def calibrate(dev):
    # Fit on 6 present + 6 absent development requests only. A higher threshold breaks ties.
    pairs=[(r['hits'][0]['score'],r['kind']=='catalog') for r in dev]
    assert len(pairs)==12 and sum(b for a,b in pairs)==6
    xs=sorted(set(a for a,b in pairs))
    ts=[xs[0]-.0001]+[(a+b)/2 for a,b in zip(xs,xs[1:])]+[xs[-1]+.0001]
    return max((sum((a>=t)==b for a,b in pairs),t) for t in ts)
def metrics(rows):
    out={}
    for split in ['dev','test','regression']:
        subset=[r for r in rows if r['split']==split and r['relevant_doc']]
        for group in ['all','catalog','risk','injection']:
            part=[r for r in subset if group=='all' or r['kind']==group]
            if part:
                ranks=[r['rank'] for r in part]
                out[split+'_'+group]={'n':len(part),**{f'recall@{k}':sum(1 for v in ranks if v<=k)/len(part) for k in [1,3,5]},'mrr':sum(1/v for v in ranks)/len(part)}
    return out
def main():
    docs,qs=dataset()
    assert len({d['id'] for d in docs})==len(docs)
    folder=ROOT/'results';folder.mkdir(exist_ok=True)
    path=folder/'vectors.npy'
    if '--vectors' in sys.argv:
        np.save(path,encode(texts(docs,qs)));return
    if '--cached' not in sys.argv:
        subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--vectors'],check=True)
    vectors=np.load(path,allow_pickle=False)
    assert len(vectors)==len(docs)+len(qs) and np.isfinite(vectors).all()
    assert np.max(np.abs(np.linalg.norm(vectors,axis=1)-1))<1e-4
    scores,indices=search(vectors[:len(docs)],vectors[len(docs):],len(docs))
    rows=[]
    for r,s,ix in zip(qs,scores,indices):
        ranking=top(docs,s,ix)
        rank=next((i+1 for i,d in enumerate(ranking) if d['doc']==r['relevant_doc']),None)
        assert rank or not r['relevant_doc']
        rows.append(dict(**r,hits=ranking[:5],rank=rank))
    correct,threshold=calibrate([r for r in rows if r['split']=='dev'])
    report=dict(encoder=E5,revision=REV,threshold=threshold,dev_correct=correct,metrics=metrics(rows),
                input_sha256={n:sha(ROOT/'data'/n) for n in ['corpus.jsonl','dev.jsonl','test.jsonl','regression.jsonl']},
                vectors_sha256=sha(path))
    save(folder/'retrieval.jsonl',rows)
    (folder/'retrieval.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
