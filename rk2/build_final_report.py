#!/usr/bin/env python3
"""Editorial Markdown-to-PDF builder; never imports/runs experiment code.

Default final mode refuses unresolved {{PLACEHOLDERS}}. --draft allows a marked
layout preview. Manual <!-- PAGE --> markers are hard page boundaries. Build
requires reportlab and pypdf; optional --make-curves uses the already audited
training JSON and Poppler, never model weights or generated test answers.
"""
import argparse
import html
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent

def default_fontdir():
    import os
    candidates = [Path(os.environ['RK2_FONT_DIR'])] if os.environ.get('RK2_FONT_DIR') else []
    candidates += [Path('/usr/share/fonts/truetype/dejavu'), Path('/usr/share/fonts/dejavu'),
                   Path('/usr/local/share/fonts/dejavu')]
    try:
        import matplotlib
        candidates.append(Path(matplotlib.get_data_path())/'fonts/ttf')
    except ImportError:
        pass
    for folder in candidates:
        if (folder/'DejaVuSans.ttf').is_file() and (folder/'DejaVuSans-Bold.ttf').is_file():
            return folder
    return candidates[0] if candidates else Path('.')

DEFAULT_FONTDIR = default_fontdir()
DEFAULT_CURVES = ROOT / 'outputs/editorial_training_curves_source.json'
DEFAULT_ASSETS = ROOT / 'outputs'


def register_fonts(fontdir):
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    for name, filename in [('RKBody','DejaVuSans.ttf'),('RKBold','DejaVuSans-Bold.ttf'),('RKMono','DejaVuSansMono.ttf')]:
        path = fontdir / filename
        if not path.is_file():
            raise FileNotFoundError(f'Required Cyrillic font missing: {path}')
        pdfmetrics.registerFont(TTFont(name, str(path)))
    pdfmetrics.registerFontFamily('RKBody',normal='RKBody',bold='RKBold',italic='RKBody',boldItalic='RKBold')


def make_curves(source, assets):
    """Plot only real audited training curves; all points preserved, no smoothing."""
    from reportlab.pdfgen import canvas
    from reportlab.lib.colors import HexColor, Color
    data = json.loads(source.read_text(encoding='utf-8'))
    trials = data['trials']
    if [t['trial'] for t in trials] != ['conservative','baseline','stronger_beta']:
        raise ValueError('Unexpected training analysis trial order')
    assets.mkdir(parents=True, exist_ok=True)
    target = assets / 'editorial_training_curves.pdf'
    c = canvas.Canvas(str(target), pagesize=(1080,650))
    c.setTitle('RK2: actual DPO training curves')
    palette = ['#246CA5','#BB6A20','#147867']
    specs = [
        ('Train loss: published windows','training_windows','loss',(0.3,0.75)),
        ('Dev preference loss (4 pairs)','dev_preference_curve','eval_loss',(0.62,0.82)),
        ('Train implicit reward margin','training_windows','rewards/margins',(-0.05,1.0)),
        ('Dev reward accuracy (4 pairs)','dev_preference_curve','eval_rewards/accuracies',(0,1.0)),
    ]
    for panel,(title,key,metric,(ymin,ymax)) in enumerate(specs):
        left = 90 + (panel % 2)*530
        bottom = 365 if panel < 2 else 95
        w,h = 400,180
        c.setFillColor(HexColor('#16344D'));c.setFont('RKBold',23)
        c.drawString(left-46,bottom+h+27,title)
        c.setLineWidth(0.8)
        for step in (0,20,40):
            x=left+w*step/40
            c.setStrokeColor(HexColor('#E1E8ED'));c.line(x,bottom,x,bottom+h)
            c.setFillColor(HexColor('#42576A'));c.setFont('RKBody',22)
            c.drawCentredString(x,bottom-27,str(step))
        ticks=[ymin,(ymin+ymax)/2,ymax]
        for v in ticks:
            y=bottom+h*(v-ymin)/(ymax-ymin)
            c.setStrokeColor(HexColor('#E1E8ED'));c.line(left,y,left+w,y)
            c.setFillColor(HexColor('#42576A'));c.setFont('RKBody',22)
            label=f'{v:.2f}'.rstrip('0').rstrip('.')
            c.drawRightString(left-10,y-7,label)
        c.setStrokeColor(HexColor('#8193A1'));c.line(left,bottom,left+w,bottom);c.line(left,bottom,left,bottom+h)
        for t,color in zip(trials,palette):
            rows=t[key]
            points=[(left+w*r['step']/40,bottom+h*(r[metric]-ymin)/(ymax-ymin)) for r in rows]
            c.setStrokeColor(HexColor(color));c.setFillColor(HexColor(color));c.setLineWidth(3)
            p=c.beginPath();p.moveTo(*points[0])
            for point in points[1:]:p.lineTo(*point)
            c.drawPath(p)
            for x,y in points:c.circle(x,y,3,stroke=0,fill=1)
    c.setFont('RKBody',22)
    for x,t,color in zip((90,395,650),trials,palette):
        c.setStrokeColor(HexColor(color));c.setLineWidth(4);c.line(x,27,x+40,27)
        c.setFillColor(HexColor('#16344D'));c.drawString(x+50,20,t['trial'])
    c.save()
    import os
    binary=shutil.which('pdftoppm') or os.environ.get('RK2_PDFTOPPM_PATH')
    if not binary: raise RuntimeError('Install Poppler/pdftoppm or set RK2_PDFTOPPM_PATH for --make-curves')
    subprocess.run([binary,'-r','140','-singlefile','-png',str(target),str(assets/'editorial_training_curves')],check=True,capture_output=True)
    return target


def inline(text):
    """Small explicit Markdown subset; no input HTML execution."""
    escaped=html.escape(str(text))
    escaped=re.sub(r'\[([^\]]+)\]\((https?://[^\s)]+)\)',lambda m:f'<link href="{m[2]}" color="#185F91">{m[1]}</link>',escaped)
    escaped=re.sub(r'`([^`]+)`',r'<font name="RKBody">\1</font>',escaped)
    escaped=re.sub(r'\*\*([^*]+)\*\*',r'<b>\1</b>',escaped)
    return escaped


def render_pdf(md_path, target, fontdir, draft):
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, KeepTogether
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.colors import HexColor, white
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from pypdf import PdfReader
    raw=md_path.read_text(encoding='utf-8')
    placeholders=sorted(set(re.findall(r'\{\{[^{}]+\}\}',raw)))
    if placeholders and not draft:
        raise ValueError(f'Final PDF refused: {len(placeholders)} unresolved editorial blocks')
    pages=re.split(r'^<!-- PAGE -->\s*$',raw,flags=re.MULTILINE)
    if not 5<=len(pages)<=10:
        raise ValueError(f'Expected 5-10 declared pages, got {len(pages)}')
    width=A4[0]-90
    ink=HexColor('#192F42');blue=HexColor('#145F94')
    styles={
        'p':ParagraphStyle('body',fontName='RKBody',fontSize=10.2,leading=14.2,textColor=ink,spaceAfter=7,splitLongWords=True),
        'h1':ParagraphStyle('h1',fontName='RKBold',fontSize=18.5,leading=23,textColor=blue,spaceAfter=13,keepWithNext=True),
        'h2':ParagraphStyle('h2',fontName='RKBold',fontSize=11.7,leading=15.2,textColor=ink,spaceBefore=8,spaceAfter=7,keepWithNext=True),
        'quote':ParagraphStyle('quote',fontName='RKBody',fontSize=10.1,leading=14,textColor=ink,leftIndent=8,rightIndent=8,spaceBefore=2,spaceAfter=9,borderPadding=6,borderWidth=.4,borderColor=HexColor('#C9D9E5'),backColor=HexColor('#F3F7FA')),
        'cell':ParagraphStyle('cell',fontName='RKBody',fontSize=10,leading=13.1,textColor=ink,splitLongWords=True),
        'th':ParagraphStyle('th',fontName='RKBold',fontSize=10,leading=13.1,textColor=ink,splitLongWords=True),
        'placeholder':ParagraphStyle('placeholder',fontName='RKBold',fontSize=10.2,leading=14.4,textColor=HexColor('#785B17'),backColor=HexColor('#FFF4D9'),borderPadding=7,spaceBefore=4,spaceAfter=10),
    }
    def para(s,style='p'):
        return Paragraph(inline(s),styles[style])
    def table(lines):
        records=[[cell.strip() for cell in line.strip().strip('|').split('|')] for line in lines]
        records=[r for r in records if not all(re.fullmatch(r':?-+:?',v.replace(' ','')) for v in r)]
        n=len(records[0])
        if not all(len(r)==n for r in records):raise ValueError('Ragged Markdown table')
        fractions={2:[.31,.69],3:[.29,.39,.32],4:[.35,.15,.24,.26],5:[.32,.17,.17,.17,.17],6:[.28,.14,.14,.14,.14,.16],7:[.28,.12,.12,.12,.12,.12,.12]}.get(n)
        if fractions is None:raise ValueError(f'Unsupported table width {n}')
        out=Table([[para(cell,'th' if row==0 else 'cell') for cell in r] for row,r in enumerate(records)],colWidths=[width*f for f in fractions],hAlign='LEFT',repeatRows=1)
        out.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('BACKGROUND',(0,0),(-1,0),HexColor('#E8F0F6')),('ROWBACKGROUNDS',(0,1),(-1,-1),[white,HexColor('#F7F9FB')]),('LINEBELOW',(0,0),(-1,0),.6,HexColor('#B8CDDD')),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
        return out
    story=[]
    for index,page in enumerate(pages):
        if index:story.append(PageBreak())
        lines=page.splitlines();i=0
        while i<len(lines):
            line=lines[i].strip()
            if not line or line.startswith('<!--'):i+=1;continue
            if line.startswith('|'):
                block=[]
                while i<len(lines) and lines[i].strip().startswith('|'):block.append(lines[i]);i+=1
                story.extend([table(block),Spacer(1,7)]);continue
            if line.startswith('# '):story.append(para(line[2:],'h1'));i+=1;continue
            if line.startswith('## '):story.append(para(line[3:],'h2'));i+=1;continue
            if re.fullmatch(r'\{\{[^{}]+\}\}',line):
                story.append(para('Ожидается финальный блок: '+line[2:-2],'placeholder'));i+=1;continue
            im=re.fullmatch(r'!\[([^\]]*)\]\(([^)]+)\)',line)
            if im:
                path=Path(im[2]);path=path if path.is_absolute() else md_path.parent/path
                iw,ih=ImageReader(str(path)).getSize();height=width*ih/iw
                if height>310:raise ValueError('Figure too tall for readable manual page layout')
                story.extend([Image(str(path),width=width,height=height),Spacer(1,7)]);i+=1;continue
            if line.startswith('- '):
                story.append(Paragraph(inline(line[2:]),styles['p'],bulletText='•'));i+=1;continue
            if line.startswith('> '):
                story.append(para(line[2:],'quote'));i+=1;continue
            block=[line];i+=1
            while i<len(lines) and lines[i].strip() and not lines[i].strip().startswith(('#','|','<!--','- ','> ','![')) and not re.fullmatch(r'\{\{[^{}]+\}\}',lines[i].strip()):block.append(lines[i].strip());i+=1
            story.append(para(' '.join(block)))
    target.parent.mkdir(parents=True,exist_ok=True)
    def decorate(c,doc):
        c.setStrokeColor(HexColor('#D7E3EC'));c.line(45,805,A4[0]-45,805)
        c.setFillColor(HexColor('#5E7589'));c.setFont('RKBody',8)
        c.drawString(45,815,'Гулямов Рахим | Генеративные языковые модели | РК2')
        c.drawString(45,27,('ЧЕРНОВИК · ' if draft else '')+'Автосервис · DPO · 13.12.2026')
        c.drawRightString(A4[0]-45,27,f'{doc.page} / {len(pages)}')
    doc=SimpleDocTemplate(str(target),pagesize=A4,leftMargin=45,rightMargin=45,topMargin=57,bottomMargin=44,title='РК2. Автосервис: DPO и оценка',author='Гулямов Рахим')
    doc.build(story,onFirstPage=decorate,onLaterPages=decorate)
    reader=PdfReader(target);actual=len(reader.pages)
    if actual!=len(pages):raise ValueError(f'Layout overflow: declared {len(pages)} pages, actual {actual}; shorten content before final build')
    qc={'pdf':target.name,'declared_pages':len(pages),'actual_pages':actual,'draft':draft,'unresolved_blocks':placeholders,'body_font_pt':10.2,'table_font_pt':10,'page_text_chars':[len(p.extract_text() or '') for p in reader.pages]}
    (target.with_suffix('.layout.json')).write_text(json.dumps(qc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return qc


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--md',type=Path,default=ROOT/'REPORT_FINAL_RK2.md')
    parser.add_argument('--out',type=Path,default=ROOT/'REPORT_FINAL_RK2.pdf')
    parser.add_argument('--fonts',type=Path,default=DEFAULT_FONTDIR)
    parser.add_argument('--draft',action='store_true')
    parser.add_argument('--make-curves',action='store_true')
    parser.add_argument('--curve-json',type=Path,default=DEFAULT_CURVES)
    parser.add_argument('--assets',type=Path,default=DEFAULT_ASSETS)
    args=parser.parse_args();register_fonts(args.fonts)
    if args.make_curves:make_curves(args.curve_json,args.assets)
    print(json.dumps(render_pdf(args.md,args.out,args.fonts,args.draft),ensure_ascii=False))

if __name__=='__main__':main()
