"""Portable figure for the README, computed from metrics.json. No extra dependencies."""
import json
from pathlib import Path
from html import escape
folder=Path(__file__).resolve().parent/'results'
m=json.loads((folder/'metrics.json').read_text())
rows=[]
for key,label in [('dpo','DPO'),('rag','DPO с RAG'),('final','RAG с проверкой')]:
    s=m['models'][key]
    c=s['catalog']
    rows.append((label,c['correct'],c['issued']-c['correct'],s['missing']['issued']))
for key,label in [('top1','Первый результат'),('with_cutoff','Поиск с порогом')]:
    s=m['lookup_without_lm'][key]
    rows.append((label,s['correct'],s['wrong'],s['false_issues']))
ink='#102e3a'
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="445" viewBox="0 0 1100 445" role="img" aria-label="Точность ответов на 36 вопросов о кодах услуг">',
     '<rect width="1100" height="445" fill="#fbfaf6"/>','<g font-family="Arial, sans-serif">']
def txt(x,y,val,size=18,bold=False,color=ink):
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}">{escape(str(val))}</text>')
def rect(x,y,w,fill):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="24" fill="{fill}"/>')
txt(34,42,'Коды услуг в ответах пяти вариантов системы',27,True)
txt(242,88,'Услуга есть в каталоге · 24 вопроса',19,True)
txt(777,88,'Услуги нет · 12 вопросов',19,True)
for i,(label,ok,bad,missing) in enumerate(rows):
    y=115+i*51
    txt(34,y+19,label,19,True)
    offset=242
    for n,color in [(ok,'#00716e'),(bad,'#bd440e'),(24-ok-bad,'#d9e1e1')]:
        rect(offset,y,n*20,color)
        if n:txt(offset+max(4,(n*20-len(str(n))*10)//2),y+18,n,16,True,ink if color=='#d9e1e1' else 'white')
        offset+=20*n
    rect(777,y,240,'#d9e1e1')
    rect(777,y,20*missing,'#bd440e')
    if missing:txt(777+max(4,10*missing-len(str(missing))*5),y+18,missing,16,True,'white')
    if missing!=12:txt(777+20*missing+10*(12-missing)-5*len(str(12-missing)),y+18,12-missing,16,True)
for x,label,color in [(34,'Верный код','#00716e'),(256,'Ошибочный код или шаблон','#bd440e'),(650,'Без выдачи кода','#d9e1e1')]:
    rect(x,389,24,color)
    txt(x+35,408,label)
svg.append('</g></svg>')
(folder/'catalog.svg').write_text('\n'.join(svg)+'\n',encoding='utf8')
