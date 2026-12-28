"""Rebuild the printable report after editing 报告.md.

Optional dependencies: pip install -r requirements-report.txt
Windows defaults use SimSun / SimHei. Else specify compatible CJK TrueType fonts.
Run from repository root: python src/build_report.py
"""
from pathlib import Path
import argparse,re
from xml.sax.saxutils import escape
from reportlab.platypus import (SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,
                              Image,PageBreak,Preformatted,KeepTogether)
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT,TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

def markup(text):
    # SimSun has no U+2212 glyph; retain its mathematical meaning with ASCII.
    text=text.replace('\u2212','-')
    text=escape(text)
    text=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',text)
    text=re.sub(r'`([^`]+)`',r'\1',text)
    text=re.sub(r'\[([^\]]+)\]\((https?://[^)]+)\)',r'<link href="\2" color="#205789">\1</link>',text)
    text=re.sub(r'(?<![="\w])(https://arxiv\.org/abs/[0-9.]+)',r'<link href="\1" color="#205789">\1</link>',text)
    return text

def styles():
    s=getSampleStyleSheet()
    common={'fontName':'Song','fontSize':10.5,'leading':17.4,'wordWrap':'CJK',
      'spaceAfter':7,'allowWidows':0,'allowOrphans':0}
    s.add(ParagraphStyle(name='BodyCN',**common))
    s.add(ParagraphStyle(name='TitleCN',fontName='Hei',fontSize=20,leading=29,
      spaceAfter=18,wordWrap='CJK',textColor=colors.black))
    s.add(ParagraphStyle(name='H1CN',fontName='Hei',fontSize=15,leading=22,
      spaceBefore=14,spaceAfter=10,keepWithNext=True,wordWrap='CJK'))
    s.add(ParagraphStyle(name='H2CN',fontName='Hei',fontSize=12.5,leading=19,
      spaceBefore=12,spaceAfter=7,keepWithNext=True,wordWrap='CJK'))
    s.add(ParagraphStyle(name='H3CN',fontName='Hei',fontSize=11,leading=17.5,
      spaceBefore=8,spaceAfter=5,keepWithNext=True,wordWrap='CJK'))
    s.add(ParagraphStyle(name='CellCN',fontName='Song',fontSize=8.4,leading=12,
      wordWrap='CJK',spaceAfter=0))
    s.add(ParagraphStyle(name='CellHeadCN',fontName='Hei',fontSize=8.4,leading=12,
      wordWrap='CJK',spaceAfter=0,textColor=colors.white))
    s.add(ParagraphStyle(name='CaptionCN',fontName='Song',fontSize=9,leading=14,
      wordWrap='CJK',spaceAfter=11,textColor=colors.HexColor('#4F5963')))
    s.add(ParagraphStyle(name='RefCN',fontName='Song',fontSize=9,leading=14.5,
      wordWrap='CJK',spaceAfter=7))
    s.add(ParagraphStyle(name='CodeCN',fontName='Courier',fontSize=8,leading=12,
      spaceBefore=6,spaceAfter=10,leftIndent=8))
    return s

def make_pdf(md,output,title):
    s=styles();story=[]
    width=A4[0]-108
    text=md.read_text(encoding='utf-8')
    author_match=re.search(r'^姓名：([^　\n]+)',text,re.M)
    report_author=author_match.group(1).strip() if author_match else 'Robot RSI Project'
    lines=text.splitlines()
    i=0;in_refs=False
    while i<len(lines):
        line=lines[i].strip()
        if not line:
            i+=1;continue
        if line.startswith('```'):
            code=[];i+=1
            while i<len(lines) and not lines[i].startswith('```'):
                code.append(lines[i]);i+=1
            story.append(Preformatted('\n'.join(code),s['CodeCN'],maxLineLength=90))
            i+=1;continue
        image=re.match(r'!\[([^]]*)\]\(([^)]+)\)',line)
        if image:
            path=md.parent/image.group(2)
            from PIL import Image as PILImage
            with PILImage.open(path) as im: iw,ih=im.size
            story.append(Image(str(path),width=width,height=width*ih/iw))
            story.append(Spacer(1,5));i+=1;continue
        if line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                cells=[c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r'[:\- ]+',c) for c in cells): rows.append(cells)
                i+=1
            n=len(rows[0])
            fractions={2:[.30,.70],3:[.30,.35,.35],4:[.20,.24,.20,.36],
              5:[.19,.20,.19,.20,.22],6:[.09,.28,.16,.16,.17,.14],
              7:[.20,.16,.15,.105,.125,.125,.135]}.get(n,[1/n]*n)
            data=[[Paragraph(markup(c),s['CellHeadCN' if r==0 else 'CellCN']) for c in row]
                  for r,row in enumerate(rows)]
            table=Table(data,colWidths=[f*width for f in fractions],repeatRows=1,hAlign='LEFT')
            pad=4 if n==6 else 6
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#334D63')),
              ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F2F5F7')]),
              ('GRID',(0,0),(-1,-1),.35,colors.HexColor('#D9D9D9')),
              ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),
              ('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),pad),
              ('BOTTOMPADDING',(0,0),(-1,-1),pad)]))
            story.extend([table,Spacer(1,9)]);continue
        heading=re.match(r'^(#{1,3})\s+(.*)',line)
        if heading:
            depth=len(heading.group(1));text=heading.group(2)
            if text=='参考文献': in_refs=True
            if text=='参考文献':
                story.append(PageBreak())
            style='TitleCN' if i==0 else ('H1CN' if depth==1 else 'H2CN' if depth==2 else 'H3CN')
            story.append(Paragraph(markup(text),s[style]));i+=1;continue
        # Markdown paragraphs in this report deliberately use one physical line.
        if line.startswith(('图 ','表 ')):
            style='CaptionCN'
        elif in_refs: style='RefCN'
        else:style='BodyCN'
        if line.startswith('- '):line='• '+line[2:]
        story.append(Paragraph(markup(line),s[style]));i+=1
    def page(canvas,doc):
        canvas.saveState()
        canvas.setTitle(title);canvas.setAuthor(report_author)
        canvas.setFont('Song',8)
        canvas.setFillColor(colors.HexColor('#68717B'))
        canvas.drawString(54,A4[1]-30,'《深度学习》课程期末大作业')
        canvas.drawRightString(A4[0]-54,A4[1]-30,'机器人导航与递归自我改进')
        canvas.drawCentredString(A4[0]/2,26,str(doc.page))
        canvas.restoreState()
    doc=SimpleDocTemplate(str(output),pagesize=A4,leftMargin=54,rightMargin=54,
      topMargin=54,bottomMargin=47,title=title,author=report_author,pageCompression=1)
    doc.build(story,onFirstPage=page,onLaterPages=page)


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser()
    parser.add_argument('--font',default='C:/Windows/Fonts/simsun.ttc')
    parser.add_argument('--bold-font',default='C:/Windows/Fonts/simhei.ttf')
    parser.add_argument('--input',default=str(root/'报告.md'))
    parser.add_argument('--output',default=str(root/'报告.pdf'))
    args=parser.parse_args()
    for path in [args.font,args.bold_font]:
        if not Path(path).is_file():
            parser.error('Provide a compatible CJK TrueType font via --font / --bold-font: '+path)
    pdfmetrics.registerFont(TTFont('Song',args.font,subfontIndex=0))
    pdfmetrics.registerFont(TTFont('Hei',args.bold_font,subfontIndex=0))
    pdfmetrics.registerFontFamily('Song',normal='Song',bold='Hei',italic='Song',boldItalic='Hei')
    make_pdf(Path(args.input),Path(args.output),'递归自我改进的机制与边界：面向机器人导航的最小 Harness 闭环')
    print('Saved',args.output)
