"""Add a checked, clickable chapter TOC before an existing report PDF.

The body pages remain byte-for-byte unchanged. Optional front PDFs are placed
before the TOC. Dependencies are listed in requirements-report.txt.
"""
from pathlib import Path
import argparse,hashlib,io,json,re
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from pypdf import PdfReader,PdfWriter
from pypdf.annotations import Link
from pypdf.generic import Fit


def normalize(text):
    return re.sub(r'\s+','',text)


def headings(markdown,reader):
    page_lines=[{normalize(line) for line in page.extract_text().splitlines()}
                for page in reader.pages]
    result=[]
    for i,line in enumerate(markdown.read_text(encoding='utf-8').splitlines()):
        match=re.match(r'^(#{1,2})\s+(.+)',line)
        if not match or i==0:
            continue
        title=match.group(2)
        hits=[j+1 for j,lines in enumerate(page_lines) if normalize(title) in lines]
        if len(hits)!=1:
            raise ValueError(f'Expected one heading occurrence: {title!r}, found {hits}')
        result.append({'title':title,'level':len(match.group(1)),
                       'body_page':hits[0]})
    return result


def create_toc(entries,page_size):
    width,height=page_size
    stream=io.BytesIO()
    c=canvas.Canvas(stream,pagesize=page_size)
    c.setTitle('目录')
    c.setFont('TocHei',20)
    c.drawCentredString(width/2,height-76,'目　录')
    c.setFont('TocSong',9)
    c.setFillColor(colors.HexColor('#666666'))
    c.drawString(64,height-109,'页码按正文页脚编号；目录条目可点击跳转。')
    c.drawRightString(width-64,height-109,'页码')
    y=height-146
    for row in entries:
        part=row['level']==1
        numbered=bool(re.match(r'^\d+\s',row['title']))
        left=64+(20 if numbered else 0)
        font='TocHei' if part else 'TocSong'
        size=12 if part else 11
        title=re.sub(r'\s+',' ',row['title'])
        c.setFillColor(colors.black)
        c.setFont(font,size)
        c.drawString(left,y,title)
        right=width-64
        end=left+pdfmetrics.stringWidth(title,font,size)
        c.saveState()
        c.setStrokeColor(colors.HexColor('#777777'))
        c.setLineWidth(.45)
        c.setDash(.7,2.3)
        c.line(end+10,y+2,right-28,y+2)
        c.restoreState()
        c.drawRightString(right,y,str(row['body_page']))
        row['toc_link_rect']=[left,y-4,right,y+size+4]
        y-=32 if part else 29
    if y<70:
        raise ValueError('Chapter TOC is too long for one page')
    c.setFont('Times-Roman',9)
    c.setFillColor(colors.HexColor('#666666'))
    c.drawCentredString(width/2,26,'I')
    c.save()
    stream.seek(0)
    return stream


def main():
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser()
    p.add_argument('--body',type=Path,default=root/'报告.pdf')
    p.add_argument('--markdown',type=Path,default=root/'报告.md')
    p.add_argument('--front',type=Path,action='append',default=[])
    p.add_argument('--output',type=Path,default=root/'报告_含目录.pdf')
    p.add_argument('--toc-output',type=Path)
    p.add_argument('--map-output',type=Path)
    p.add_argument('--font',default='C:/Windows/Fonts/simsun.ttc')
    p.add_argument('--bold-font',default='C:/Windows/Fonts/simhei.ttf')
    args=p.parse_args()
    pdfmetrics.registerFont(TTFont('TocSong',args.font,subfontIndex=0))
    pdfmetrics.registerFont(TTFont('TocHei',args.bold_font,subfontIndex=0))
    body=PdfReader(args.body)
    rows=headings(args.markdown,body)
    size=(float(body.pages[0].mediabox.width),float(body.pages[0].mediabox.height))
    toc=create_toc(rows,size)
    if args.toc_output:
        args.toc_output.parent.mkdir(parents=True,exist_ok=True)
        args.toc_output.write_bytes(toc.getvalue())
    writer=PdfWriter()
    front_count=0
    for path in args.front:
        front=PdfReader(path)
        writer.append(front,outline_item=path.stem)
        front_count+=len(front.pages)
    toc_index=front_count
    writer.append(PdfReader(toc),outline_item='目录')
    body_index=toc_index+1
    writer.append(body,import_outline=False)
    part_parent=None
    for row in rows:
        target=body_index+row['body_page']-1
        writer.add_annotation(toc_index,Link(rect=row['toc_link_rect'],
            target_page_index=target,fit=Fit.fit()))
        numbered=bool(re.match(r'^\d+\s',row['title']))
        if row['level']==1:
            part_parent=writer.add_outline_item(row['title'],target)
        else:
            writer.add_outline_item(row['title'],target,
                 parent=part_parent if numbered else None)
        row['final_pdf_page']=target+1
    writer.set_page_label(toc_index,toc_index,style='/R',start=1)
    writer.set_page_label(body_index,len(writer.pages)-1,style='/D',start=1)
    writer.add_metadata({'/Title':body.metadata.title or '课程报告',
                         '/Author':body.metadata.author or 'Robot RSI Project',
                         '/Subject':'含可点击目录的课程报告'})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    writer.write(args.output)
    final=PdfReader(args.output)
    assert len(final.pages)==len(body.pages)+front_count+1
    assert all(a.get_contents().get_data()==b.get_contents().get_data()
               for a,b in zip(final.pages[body_index:],body.pages))
    assert len(final.pages[toc_index].get('/Annots',[]))==len(rows)
    record={'output':args.output.name,'total_pages':len(final.pages),
        'front_pages':front_count,'toc_pages':1,'body_pages':len(body.pages),
        'toc_pdf_page':toc_index+1,'body_first_pdf_page':body_index+1,
        'body_unchanged':True,'clickable_entries':len(rows),'entries':rows,
        'body_sha256':hashlib.sha256(args.body.read_bytes()).hexdigest()}
    if args.map_output:
        args.map_output.parent.mkdir(parents=True,exist_ok=True)
        args.map_output.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in record.items() if k!='entries'},ensure_ascii=True))


if __name__=='__main__':main()
