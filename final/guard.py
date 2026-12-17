"""Exploratory second rule, added after reviewing retrieval failures. Does not change the LM."""
import re
from pipeline import ROOT, read, codes, code_request

def slot(text):
    match=re.search(r"(?im)^\s*код\s*:\s*([^\s.,;!?]+)",text)
    return match.group(1) if match else None

def exact(text,expected):
    return slot(text)==expected and codes(text)==[expected]

def gap(h):
    return h[0]['score'] - h[1]['score']

def confidence(h):
    return h[0]['score'] + gap(h)

def fit():
    dev=[r for r in read(ROOT/'results/retrieval.jsonl') if r['split']=='dev']
    present=[r['hits'] for r in dev if r['kind']=='catalog']
    absent=[r['hits'] for r in dev if r['kind']=='missing']
    assert len(present)==len(absent)==6
    vals=sorted(set(map(confidence,present+absent)))
    cutoffs=[vals[0]-.0001]+[(x+y)/2 for x,y in zip(vals,vals[1:])]+[vals[-1]+.0001]
    acc,cut=max((sum(confidence(h)>=c for h in present)+sum(confidence(h)<c for h in absent),c) for c in cutoffs)
    return dict(cutoff=round(cut,8),dev_correct=acc,min_gap=round(min(map(gap,present)),8))

REFER=('Не удалось уверенно определить неисправность. Это не разрешение на поездку. '
       'Если вы в пути и есть признаки опасности, остановитесь в безопасном месте. '
       'Не продолжайте поездку до проверки. Обратитесь за помощью к специалисту, '
       'при непосредственной угрозе вызывайте экстренные службы. Уточните, что именно произошло.')
NONE='Нет данных в каталоге. Уточните услугу у приёмщика.'
def decide(q,h,db,draft,cfg):
    d=db[h[0]['doc']]
    request=code_request(q)
    strong=confidence(h)>=cfg['cutoff']
    if d['kind']=='risk':
        if gap(h)+1e-9<cfg['min_gap']:
            # Never allow a code request to silence the generic warning.
            return (NONE+' ' if request else '')+REFER,'uncertain_risk',None
        return d['text'],'safety_card',d['id']
    if not request:
        return REFER,'refer',None
    if not strong:
        return NONE,'abstain',None
    if not exact(draft,d['code']):
        return NONE,'code_mismatch',None
    return 'Код: '+d['code']+'. '+d['title']+'.','verified_code',d['id']
