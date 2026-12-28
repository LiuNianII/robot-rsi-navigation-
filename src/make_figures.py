"""Publication figures from logged results, using ReportLab's vector graphics.

Optional authoring dependency: reportlab>=4. No dependency on it for experiments.
Run from repository root: python src/make_figures.py
"""
from pathlib import Path
import json
from statistics import mean,stdev
from reportlab.graphics.shapes import Drawing,Line,Rect,String,PolyLine,Polygon,Circle
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics import renderPDF,renderSVG
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT=Path(__file__).resolve().parents[1]
RESULT=ROOT/'results/reference'
OUT=ROOT/'figures'
BLUE=colors.HexColor('#205789');RED=colors.HexColor('#B54436')
GRAY=colors.HexColor('#60666C');LIGHT=colors.HexColor('#E6EEF5')
FONT='Helvetica'

def label(d,x,y,text,size=10,color=colors.black,anchor='start'):
    d.add(String(x,y,text,fontName=FONT,fontSize=size,fillColor=color,textAnchor=anchor))

def save(name,d):
    OUT.mkdir(exist_ok=True)
    renderPDF.drawToFile(d,str(OUT/(name+'.pdf')))
    renderSVG.drawToFile(d,str(OUT/(name+'.svg')))

def axes(d,x,y,w,h,ymax=1):
    for f in [0,.2,.4,.6,.8,1.0]:
        yy=y+h*f
        d.add(Line(x,yy,x+w,yy,strokeColor=colors.HexColor('#D9DDE1'),strokeWidth=.4))
        label(d,x-8,yy-3,str(round(ymax*f,1)),9,GRAY,'end')
    d.add(Line(x,y,x+w,y,strokeColor=GRAY))
    d.add(Line(x,y,x,y+h,strokeColor=GRAY))

def curve():
    d=Drawing(580,290);x,y,w,h=50,45,490,205
    axes(d,x,y,w,h)
    curves=[json.loads((RESULT/f'seed_{i}/rsi_retrospective_curve.json').read_text()) for i in range(5)]
    bounds=[[c[t]['test_success'] for c in curves] for t in range(13)]
    points=[v for t,a in enumerate(bounds) for v in [x+w*t/12,y+h*max(a)]]
    points +=[v for t,a in reversed(list(enumerate(bounds))) for v in [x+w*t/12,y+h*min(a)]]
    d.add(Polygon(points,fillColor=LIGHT,strokeColor=None))
    for metric,color,dash in [('validation_success',BLUE,None),('test_success',RED,[5,3])]:
        values=[[c[t][metric] for c in curves] for t in range(13)]
        upper=[max(v) for v in values];lower=[min(v) for v in values]
        points=[v for t,a in enumerate(values) for v in [x+w*t/12,y+h*mean(a)]]
        d.add(PolyLine(points,strokeColor=color,strokeWidth=2,strokeDashArray=dash))
    for t in range(13):label(d,x+w*t/12,y-16,str(t),9,GRAY,'middle')
    label(d,50,270,'RSI deployed checkpoints: mean across 5 independent runs',12)
    label(d,310,12,'Candidate round',10,GRAY,'middle')
    label(d,390,85,'Validation',10,BLUE)
    label(d,390,68,'Test (retrospective)',10,RED)
    label(d,55,255,'Success rate',9,GRAY)
    label(d,390,51,'Shading: test min-max',9,GRAY)
    save('01_learning_curve',d)

def bars():
    s=json.loads((RESULT/'summary.json').read_text())
    names=['neural','hand_fixed','rsi','random_search','blind_mutation','no_rollback']
    labels=['Neural','Fixed','RSI','Random','Blind','No rollback']
    d=Drawing(580,295);x,y,w,h=50,60,490,195
    axes(d,x,y,w,h)
    for i,(name,lab) in enumerate(zip(names,labels)):
        yy=s['aggregate'][name]['test']['success']['mean']
        sd=s['aggregate'][name]['test']['success']['sd']
        xx=x+(i+.5)*w/6
        d.add(Rect(xx-22,y,44,h*yy,fillColor=BLUE if name=='rsi' else colors.HexColor('#A2B8CB'),strokeColor=None))
        top=y+h*min(1,yy+sd);bottom=y+h*max(0,yy-sd)
        d.add(Line(xx,bottom,xx,top,strokeColor=colors.black))
        d.add(Line(xx-4,top,xx+4,top,strokeColor=colors.black))
        label(d,xx,y+h*yy+8,f'{100*yy:.1f}%',9,colors.black,'middle')
        label(d,xx,y-17,lab,9,GRAY,'middle')
    label(d,50,275,'Held-out navigation success: mean +/- sample SD',12)
    label(d,50,18,'5 seeds x 120 maps; the fixed harness is a strong reference.',10,GRAY)
    save('02_method_comparison',d)

def maps():
    a=json.loads((RESULT/'seed_0/neural_test_episodes.json').read_text())
    b=json.loads((RESULT/'seed_0/rsi_test_episodes.json').read_text())
    idx=next(i for i,(x,y) in enumerate(zip(a,b)) if not x['success'] and y['success'])
    d=Drawing(580,315)
    for j,(row,title) in enumerate([(a[idx],'Neural policy'),(b[idx],'RSI harness')]):
        size=17;xx=45+j*280;yy=60
        for r in range(12):
            for c in range(12):
                d.add(Rect(xx+c*size,yy+(11-r)*size,size,size,
                    fillColor=colors.HexColor('#3F4C58') if row['grid'][r][c] else colors.white,
                    strokeColor=colors.HexColor('#CFD5DB'),strokeWidth=.3))
        points=[v for p in row['path'] for v in [xx+(p[1]+.5)*size,yy+(11.5-p[0])*size]]
        d.add(PolyLine(points,strokeColor=RED if j==0 else BLUE,strokeWidth=1.8))
        for p,t,col in [(row['start'],'S',colors.HexColor('#14805E')),(row['goal'],'G',RED)]:
            label(d,xx+(p[1]+.5)*size,yy+(11.5-p[0])*size-3,t,11,col,'middle')
        label(d,xx,280,title,12)
        label(d,xx,38,f"Success={row['success']}; actions={row['steps']}",10,GRAY)
    label(d,45,12,f'Same held-out map (seed 0, episode {idx}); S=start, G=goal.',10,GRAY)
    save('03_trajectory',d)
    (OUT/'trajectory_provenance.json').write_text(json.dumps({'seed':0,'episode_index':idx,
        'neural_steps':a[idx]['steps'],'rsi_steps':b[idx]['steps']},indent=2))

def architecture():
    d=Drawing(580,245)
    boxes=[(20,155,140,55,'Frozen neural policy','27-64-64-4 MLP'),
           (215,155,140,55,'Harness h(t)','mask / memory / recovery'),
           (410,155,145,55,'Robot simulator','success / collision / loop'),
           (215,35,140,65,'Feedback + mutation','validation only; fixed rules')]
    for x,y,w,h,t,sub in boxes:
        d.add(Rect(x,y,w,h,rx=5,fillColor=LIGHT,strokeColor=BLUE,strokeWidth=.8))
        label(d,x+w/2,y+h-21,t,11,colors.black,'middle')
        label(d,x+w/2,y+13,sub,8,GRAY,'middle')
    for x1,y1,x2,y2 in [(160,180,215,180),(355,180,410,180),(480,155,480,65),(480,65,355,65),(285,100,285,155)]:
        d.add(Line(x1,y1,x2,y2,strokeColor=BLUE,strokeWidth=1.4))
        dx,dy=x2-x1,y2-y1
        length=(dx*dx+dy*dy)**.5;ux,uy=dx/length,dy/length
        d.add(Polygon([x2,y2,x2-7*ux+3*uy,y2-7*uy-3*ux,
                       x2-7*ux-3*uy,y2-7*uy+3*ux],fillColor=BLUE,strokeColor=None))
    label(d,390,73,'diagnostics',9,GRAY)
    label(d,292,123,'accept / rollback',9,GRAY)
    label(d,20,10,'Test maps are evaluated only after the search; weights never change in the loop.',10,GRAY)
    save('00_architecture',d)

if __name__=='__main__':
    architecture();curve();bars();maps()
    print('Saved 4 PDF/SVG figures to',OUT)
