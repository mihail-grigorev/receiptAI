"""Build the submission PDF from the Markdown source; no model training."""
from pathlib import Path
import html
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon

ROOT = Path(__file__).resolve().parents[1]
FONTS = Path('C:/Windows/Fonts')
pdfmetrics.registerFont(TTFont('TNR', str(FONTS/'times.ttf')))
pdfmetrics.registerFont(TTFont('TNR-Bold', str(FONTS/'timesbd.ttf')))
pdfmetrics.registerFont(TTFont('Code', str(FONTS/'consola.ttf')))
pdfmetrics.registerFontFamily('TNR', normal='TNR', bold='TNR-Bold')
BODY = ParagraphStyle('Body', fontName='TNR', fontSize=14, leading=21,
                      alignment=TA_JUSTIFY, spaceAfter=8, firstLineIndent=12.5*mm)
HEADING = ParagraphStyle('Heading', parent=BODY, fontName='TNR-Bold', fontSize=17,
                         leading=23, firstLineIndent=0, spaceAfter=15, keepWithNext=True)
CELL = ParagraphStyle('Cell', parent=BODY, alignment=TA_LEFT, fontSize=14,
                     leading=21, firstLineIndent=0, spaceAfter=0)
COVER = ParagraphStyle('Cover', parent=BODY, alignment=TA_CENTER, firstLineIndent=0, spaceAfter=16)
CODE = ParagraphStyle('Code', fontName='Code', fontSize=9, leading=12, spaceAfter=0)
WIDTH = A4[0] - 40*mm


def diagram():
    d=Drawing(WIDTH, 238)
    nodes=['Чеки → проверки и корзины', 'Модели и временная валидация',
           'Ранжирование без видимых SKU', 'Наличие, цена, допустимость', 'Флорист → журнал → пилот']
    for i,text in enumerate(nodes):
        y=200-i*43
        d.add(Rect(45,y,WIDTH-90,31,fillColor=colors.HexColor('#edf3f0'),strokeColor=colors.HexColor('#6f8b82')))
        d.add(String(WIDTH/2,y+10,text,fontName='TNR',fontSize=14,textAnchor='middle'))
        if i<4:
            d.add(Line(WIDTH/2,y,WIDTH/2,y-12,strokeColor=colors.HexColor('#6f8b82')))
            d.add(Polygon([WIDTH/2-3,y-9,WIDTH/2+3,y-9,WIDTH/2,y-13],fillColor=colors.HexColor('#6f8b82')))
    return d


def text_markup(text):
    return html.escape(text).replace('\n','<br/>')


def blocks(section, cover=False):
    result=[]
    parts=re.split(r'\n\s*\n',section.strip())
    for part in parts:
        if part.startswith('# '):
            result.append(Paragraph(text_markup(part[2:]), HEADING))
        elif part.startswith('|'):
            rows=[]
            for line in part.splitlines():
                cells=[x.strip() for x in line.strip().split('|')[1:-1]]
                if cells and not all(re.fullmatch(r':?-+:?',x) for x in cells):
                    rows.append([Paragraph(text_markup(x),CELL) for x in cells])
            n=len(rows[0]); first=WIDTH*(.40 if n>=4 else .61)
            widths=[first]+[(WIDTH-first)/(n-1)]*(n-1)
            t=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT')
            t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e5ece8')),
                                   ('GRID',(0,0),(-1,-1),.35,colors.HexColor('#c8d3ce')),
                                   ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),5),
                                   ('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),3),
                                   ('BOTTOMPADDING',(0,0),(-1,-1),3)]))
            result.extend([t,Spacer(1,10)])
        elif part=='@architecture':
            result.extend([diagram(),Spacer(1,8)])
        else:
            result.append(Paragraph(text_markup(part),COVER if cover else BODY))
    return result


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont('TNR',10)
    canvas.drawCentredString(A4[0]/2,12*mm,str(doc.page))
    canvas.restoreState()


def build():
    text=(ROOT/'research/paper/report.md').read_text(encoding='utf-8')
    sections=text.split('<!-- PAGE -->')
    assert len(sections)==13
    story=[]
    for i,section in enumerate(sections):
        if i:story.append(PageBreak())
        story.extend(blocks(section,i==0))
    story.extend([PageBreak(),Paragraph('Приложение А. Листинг Python',HEADING),
                  Paragraph('Полный воспроизводимый базовый эксперимент из research/baseline.py. '
                            'Для запуска передайте путь к исходной книге. Остальные модели и '
                            'выполненные ноутбуки представлены в репозитории.',BODY)])
    code=(ROOT/'research/baseline.py').read_text(encoding='utf-8')
    for line in code.splitlines():
        # Wrap source at whitespace before the width limit, never clip code.
        while len(line)>87:
            cut=line.rfind(' ',0,87)
            if cut<30:cut=87
            story.append(Paragraph(text_markup(line[:cut]).replace(' ','&nbsp;'),CODE))
            line='    '+line[cut:].lstrip()
        story.append(Paragraph(text_markup(line or ' ').replace(' ','&nbsp;'),CODE))
    output=ROOT/'final/report.pdf'
    doc=SimpleDocTemplate(str(output),pagesize=A4,leftMargin=25*mm,rightMargin=15*mm,
                          topMargin=20*mm,bottomMargin=20*mm,title='receiptAI: исследование рекомендаций',
                          author='Команда receiptAI, ИСТ04')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(output)


if __name__=='__main__':
    build()
