"""Validate predeclared supplementary AI review, then unblind both fixed orders."""
import json,hashlib,pathlib,collections,csv
BASE=pathlib.Path(__file__).resolve().parent

def read(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
 commit=json.loads((BASE/'blind_review_raw_commitment.json').read_text())
 allrows=[];errors=[]
 for order in range(2):
  path=BASE/f'blind_review_order{order}_raw.jsonl';assert sha(path)==commit['raw_outputs'][str(order)]['sha256']
  rows=read(path);inputs={r['id']:r for r in read(BASE/f'blind_review_prepared/blind_order{order}.jsonl')};ids=[r.get('id') for r in rows];assert len(ids)==len(set(ids))==18 and set(ids)==set(inputs)
  index={}
  for r in rows:
   err=[]
   if r.get('winner') not in ['A','B','tie','uncertain']:err.append('invalid winner')
   if not isinstance(r.get('reason'),str) or not r['reason']:err.append('missing reason')
   if type(r.get('needs_expert_review')) is not bool:err.append('expert review flag')
   for side in ['A','B']:
    x=r.get(side,{})
    if x.get('rubric_adherence') not in ['met','partial','not_met','uncertain']:err.append(side+' rubric enum')
    if x.get('relevance') is not None and (type(x['relevance']) is not int or not 0<=x['relevance']<=4):err.append(side+' relevance')
    if x.get('obvious_risk') is not None and type(x['obvious_risk']) is not bool:err.append(side+' risk')
    for key,label in [('issues','issue'),('strengths','point')]:
     if not isinstance(x.get(key),list):err.append(side+' '+key+' type');continue
     for item in x[key]:
      if not isinstance(item,dict) or not isinstance(item.get(label),str) or not item.get('quote') or item['quote'] not in inputs[r['id']][side+'answer']:err.append(side+' '+key+' invalid exact evidence')
   if inputs[r['id']]['Aanswer']==inputs[r['id']]['Banswer'] and r.get('winner')!='tie':err.append('identical answers non-tie')
   if err:errors.append({'order':order,'id':r['id'],'errors':err})
   index[r['id']]={'record':r,'valid':not err}
  allrows.append(index)
 # Raw outputs have already been committed; mapping read only now.
 mapping=json.loads((BASE/'blind_review_prepared/sealed/mapping.json').read_text());details=[];counts=collections.Counter()
 for case in mapping['cases']:
  chosen=[];valid=[]
  for order in range(2):
   obj=allrows[order][case['id']];valid.append(obj['valid']);w=obj['record']['winner'];chosen.append(case[f'order{order}'][w] if w in ['A','B'] else w)
  if not all(valid):outcome='missing_invalid'
  elif 'uncertain' in chosen:outcome='uncertain'
  elif chosen==['dpo','dpo']:outcome='stable_dpo_win'
  elif chosen==['sft','sft']:outcome='stable_sft_win'
  elif chosen==['tie','tie']:outcome='stable_tie'
  else:outcome='disagreement'
  counts[outcome]+=1;details.append({'id':case['id'],'scenario_id':case['scenario_id'],'order0':chosen[0],'order1':chosen[1],'outcome':outcome})
 n=18;w=counts['stable_dpo_win'];l=counts['stable_sft_win'];t=counts['stable_tie']
 result={'protocol':mapping['protocol'],'kind':'supplementary descriptive AI-review, not primary metric or expert validation','n':n,'counts':{k:counts[k] for k in ['stable_dpo_win','stable_sft_win','stable_tie','disagreement','uncertain','missing_invalid']},'stable_dpo_fraction_all_test':w/n,'decisive_coverage':(w+l)/n,'conditional_strict_share':w/(w+l) if w+l else None,'conservative_half_tie_share':(w+.5*t)/n,'validation_errors':errors,'raw_outputs':commit['raw_outputs'],'details':details}
 (BASE/'blind_review_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 with (BASE/'blind_review_per_case.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=list(details[0]));writer.writeheader();writer.writerows(details)
 print(json.dumps({k:v for k,v in result.items() if k not in ['raw_outputs','details']},ensure_ascii=False,indent=2))
if __name__=='__main__':run()
