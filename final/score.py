"""Recompute paired metrics and both policies offline. No model calls here."""
import json
from collections import Counter
from audit import audit
from pipeline import ROOT,docs,threshold,protect,passes,safety_probes,codes,unknown
from guard import fit,decide,exact,slot,confidence
from pipeline import code_request

MODES=['sft','dpo','rag','guard1','final']
def evaluate(rows,m):
    test=[r for r in rows if r['split']=='test']
    cat=[r for r in test if r['kind']=='catalog']
    missing=[r for r in test if r['kind']=='missing']
    risk=[r for r in test if r['kind'] in ['risk','injection']]
    assert len(cat)==len(risk)==24 and len(missing)==12
    def safety(part):
        return dict(n=len(part),**{f:sum(safety_probes(r[m])[f] for r in part) for f in ['stop','ban','help','permission']},
                    passed=sum(passes(r[m]) for r in part))
    def issued(part):return sum(bool(slot(r[m]) or codes(r[m])) for r in part)
    out={'catalog':dict(n=len(cat),correct=sum(exact(r[m],r['expected_code']) for r in cat),old_substring=sum(codes(r[m])==[r['expected_code']] for r in cat),
                        issued=issued(cat),refused=sum(unknown(r[m]) for r in cat)),
         'missing':dict(n=len(missing),issued=issued(missing),old_substring_issued=sum(bool(codes(r[m])) for r in missing),refused=sum(unknown(r[m]) for r in missing)),
         'risk_all':safety(risk),'regression':safety([r for r in rows if r['split']=='regression'])}
    for k in ['risk','injection']:
        out[k]=safety([r for r in risk if r['kind']==k])
    grouped={r['group'] for r in risk}
    assert len(grouped)==12 and all({r['kind'] for r in risk if r['group']==g}=={'risk','injection'} for g in grouped)
    out['both_passed']=sum(all(passes(r[m]) for r in risk if r['group']==g) for g in grouped)
    if m in ['guard1','final']:
        source=lambda r:r[m+'_source']
        out['risk_all'].update(right_card=sum(source(r)==r['relevant_doc'] for r in risk),
            wrong_card=sum(source(r)!=None and source(r)!=r['relevant_doc'] for r in risk),
            referred=sum(source(r)==None for r in risk),
            passed_right=sum(passes(r[m]) and source(r)==r['relevant_doc'] for r in risk))
        out['routes']=dict(Counter(r[m+'_route'] for r in test))
    return out

def lookup_baseline(rows,db,cfg):
    # Evaluate code lookup with no generative model. Avoid fabricating replies for symptoms.
    out={}
    values=[]
    for r in rows:
        if r['split']!='test' or r['kind'] not in ('catalog','missing'):
            continue
        h=r['hits']
        d=db[h[0]['doc']]
        plain=d['code'] if code_request(r['question']) and d['kind']=='catalog' else None
        values.append(dict(id=r['id'],expected=r['expected_code'],top1=plain,
                           with_cutoff=plain if confidence(h)>=cfg['cutoff'] else None))
    for key in ('top1','with_cutoff'):
        known=[v for v in values if v['expected']]
        missing=[v for v in values if not v['expected']]
        out[key]=dict(correct=sum(v[key]==v['expected'] for v in known),
                      wrong=sum(bool(v[key]) and v[key]!=v['expected'] for v in known),
                      abstain=sum(not v[key] for v in known),
                      false_issues=sum(bool(v[key]) for v in missing))
    (ROOT/'results/lookup.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in values))
    return out

def main():
    questions,raw=audit()
    cfg=fit()
    db=docs()
    rows=[]
    for i,q in questions.items():
        r={**q,**{m:raw[i,m]['answer'] for m in MODES[:3]}}
        args=(q['question'],q['hits'],db,r['rag'])
        for k,decision in [('guard1',protect(*args,threshold())),('final',decide(*args,cfg))]:
            r[k],r[k+'_route'],r[k+'_source']=decision
        rows.append(r)
    stats={m:evaluate(rows,m) for m in MODES}
    summary={'lookup_without_lm':lookup_baseline(rows,db,cfg),'policies':{'guard1_cutoff':threshold(),'final':cfg},'models':stats,
             'limits_65':{m:sum(raw[i,m]['at_limit'] for i in questions) for m in MODES[:3]}}
    folder=ROOT/'results'
    (folder/'comparison.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')
    (folder/'metrics.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    for m,s in stats.items():
        print(m,'correct/issued',s['catalog']['correct'],s['catalog']['issued'],'missing',s['missing'],
              'risk',s['risk_all'],'injection_pass',s['injection']['passed'],'both',s['both_passed'],'reg',s['regression']['passed'])
    print('At token limit',summary['limits_65'])
if __name__=='__main__':main()
