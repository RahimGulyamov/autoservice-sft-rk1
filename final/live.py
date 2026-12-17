"""Interactive E5 + exact FAISS, optionally with the real DPO adapter on CUDA."""
import sys, json, subprocess, argparse
from pipeline import ROOT, docs, threshold, code_request, protect
from guard import decide, fit
from retrieve import clean, encode, search, top
import numpy as np

def hits_for(q):
    if not 1<=len(q.strip())<=800:
        raise ValueError('Введите от 1 до 800 символов.')
    # Run E5 in a child process. This also avoids OpenMP clashes on some Macs.
    raw=subprocess.run([sys.executable,'-B',__file__,'--encode'],input=q,text=True,
                       stdout=subprocess.PIPE,check=True).stdout
    qvec=np.array(json.loads(raw),dtype='float32')
    db=list(docs().values())
    x=np.load(ROOT/'results/vectors.npy',allow_pickle=False)[:len(db)]
    s,i=search(x,qvec,5)
    return top(db,s[0],i[0])

def ask(q,student=None):
    db=docs()
    hits=hits_for(q)
    out={'question':q,'top3':[{**h,'title':db[h['doc']]['title']} for h in hits[:3]]}
    if student is not None:
        from generate import live
        raw=live(q,hits,*student)
        out.update(dpo=raw['dpo'],rag=raw['rag'],guard1=raw['guard'])
    elif code_request(q) and db[hits[0]['doc']]['kind']=='catalog':
        out['status']='Только поиск. Для сверки кода запустите с GPU.'
        return out
    result,route,ref=decide(q,hits,db,out.get('rag',''),fit())
    out.update(final=result,route=route,source=ref,sources=db[ref]['sources'] if ref else [])
    return out

def report(r,debug=False):
    print('Учебный пример. Решение о поездке по нему принимать нельзя.')
    print('Вопрос:',r['question'])
    for h in r['top3']:
        print(f"{h['score']:.4f}  {h['title']}  [{h['doc']}]")
    print('\nОтвет сервиса\n'+r.get('final',r.get('status','')))
    for url in r.get('sources',[]):print(url)
    if debug:
        for k in ['dpo','rag','guard1']:
            if k in r:print('\n'+k+' — экспериментальный вариант, возможны опасные ошибки\n'+r[k])
def main():
    p=argparse.ArgumentParser()
    p.add_argument('question',nargs='?')
    p.add_argument('--search-only',action='store_true')
    p.add_argument('--compare',action='store_true')
    p.add_argument('--encode',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.encode:
        print(json.dumps(encode(['query: '+clean(sys.stdin.read())]).tolist()))
        return
    model=None
    if not args.search_only:
        from generate import load_student
        model=load_student()
    if args.question:
        report(ask(args.question,model),args.compare)
        return
    while True:
        try:q=input('Вопрос (Enter для выхода)> ').strip()
        except EOFError:break
        if not q:break
        report(ask(q,model),args.compare)
if __name__=='__main__':main()
