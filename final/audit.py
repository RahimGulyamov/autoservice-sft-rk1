"""Offline integrity checks, standard library, run with assertions enabled."""
import json
from generate import ROOT, read, docs, messages, MODES, BASE, REV, digest, WEIGHTS

def audit(name='generations'):
    if not __debug__:
        raise RuntimeError('Run without -O')
    folder=ROOT/'results'
    db=docs()
    report=json.loads((folder/'retrieval.json').read_text())
    for n,h in report['input_sha256'].items():
        assert digest(ROOT/'data'/n)==h,n
    assert digest(folder/'vectors.npy')==report['vectors_sha256']
    queries=sum([read(ROOT/f'data/{s}.jsonl') for s in ['dev','test','regression']],[])
    retrieved=read(folder/'retrieval.jsonl')
    assert len(db)==52 and len(retrieved)==len(queries)==len(set(r['id'] for r in queries))==77
    assert len({r['question'] for r in queries})==77
    assert len(set(d['code'] for d in db.values() if d['code']))==40
    for r,q in zip(retrieved,queries):
        assert all(r[k]==v for k,v in q.items())
        assert len({h['doc'] for h in r['hits']})==5
        assert all(h['doc'] in db for h in r['hits'])
        assert r['hits']==sorted(r['hits'],key=lambda h:-h['score'])
        assert next((i for i,h in enumerate(r['hits'],1) if h['doc']==r['relevant_doc']),None)==(r['rank'] if (r['rank'] or 100)<=5 else None)
        if r['relevant_doc']:
            assert r['expected_code']==db[r['relevant_doc']]['code']
    data={r['id']:r for r in retrieved if r['split']!='dev'}
    if name=='smoke':
        data=dict(list(data.items())[:2])
    meta=json.loads((folder/(name+'.meta.json')).read_text())
    assert meta['weights']==WEIGHTS and meta['base']==BASE and meta['revision']==REV
    for key,foldername in [('sft','sft_weights'),('dpo','weights')]:
        assert digest(ROOT/foldername/'adapter_model.safetensors')==WEIGHTS[key]
    for p,h in meta['inputs'].items():
        assert digest(ROOT/p)==h,p
    rows=read(folder/(name+'.jsonl'))
    got={}
    for g in rows:
        key=(g['id'],g['mode'])
        assert key not in got and g['answer'].strip() and 0<g['new_tokens']<=meta['max_new_tokens'],key
        q=data[key[0]]
        adapter,ctx=MODES[key[1]]
        assert g['adapter_sha256']==WEIGHTS[adapter]
        assert g['prompt']==messages(q['question'],q['hits'],db,ctx),key
        got[key]=g
    assert set(got)=={(q,m) for q in data for m in MODES}
    print('OK',name,len(got),'answers and prompts,',len(db),'cards, SHA256',digest(folder/(name+'.jsonl')))
    return data,got
if __name__=='__main__':
    if (ROOT/'results/smoke.jsonl').is_file(): audit('smoke')
    audit()
