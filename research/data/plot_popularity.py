from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import csv
root=Path(__file__).resolve().parent
data=list(csv.DictReader((root/'popularity.csv').open(encoding='utf-8-sig')))
im=Image.new('RGB',(2200,1340),'#F5F6F1');d=ImageDraw.Draw(im)
ink='#113D39';muted='#506764'
def txt(x,y,s,n=28,c=ink,b=False,right=False):
 font=ImageFont.truetype('C:/Windows/Fonts/'+('segoeuib' if b else 'segoeui')+'.ttf',n)
 d.text((x,y),s,font=font,fill=c,anchor='ra' if right else 'la')
txt(90,54,'receiptAI     /     МАЙ — АВГУСТ 2026',28,muted,True)
txt(85,110,'Что покупают отдельно и вместе с другими товарами',68,ink,True)
txt(90,221,'Шесть самых частых товаров в каждой группе. Длина полосы показывает долю чеков внутри группы.',35,muted)
labels={'Гвоздика одноголовая красная': 'Гвоздика красная, одноголовая', 'Открытки конвертом 1 кат (с днем рождения (рус))': 'Открытка «С днём рождения»', 'Открытки конвертом 1 кат (поздравляю (-ем) (рус))': 'Открытка «Поздравляю», 1 кат.', 'Роза 70 красная (Эксплорер)': 'Роза красная «Эксплорер», 70', 'Открытки конвертом 16,9*9,4см (Поздравляю (-ем))': 'Открытка «Поздравляю», 16,9 × 9,4 см', 'Роза 70 белая (Мондиал)': 'Роза белая «Мондиал», 70', 'Смесь для цветов "ЦВЕТОВАZA"': 'Смесь для цветов «ЦВЕТОВАZA»', 'Лента Пластик_ (Ширина 0.5 см, Белая)': 'Лента пластиковая белая, 0,5 см', 'Пистакия пучок': 'Пистакия, пучок', 'Слюда прозрачная м*70см': 'Слюда прозрачная, 70 см', 'Лента атласная (Ширина 2.5 см, Белая)': 'Лента атласная белая, 2,5 см', 'Оазис кирпич зеленый': 'Оазис, зелёный кирпич'}
for j,(key,title,n,color) in enumerate([('single','Один товар',755,'#C45231'),('multi','Два товара и больше',1528,'#087D70')]):
 x=85+j*1030
 d.rounded_rectangle((x,315,x+995,1175),30,'white')
 txt(x+40,351,title,46,color,True);txt(x+945,365,f'{n:,} чеков'.replace(',',' '),31,muted,True,True)
 for i,row in enumerate(sorted(data,key=lambda r:-int(r[key+'_receipts']))[:6]):
  num=int(row[key+'_receipts']);pct=100*num/n;y=460+i*115
  print(num,row['product_name_cleaned'])
  txt(x+40,y,labels.get(row['product_name_cleaned'],row['product_name_cleaned'][:35]),32,ink,True)
  txt(x+950,y,str(num)+'  ·  '+f'{pct:.2f}'.replace('.',',')+' %',31,color,True,True)
  d.rounded_rectangle((x+40,y+60,x+950,y+80),9,'#EAF0EB')
  d.rounded_rectangle((x+40,y+60,x+40+910*pct/40,y+80),9,color)
txt(90,1215,'Единая шкала 0–40 %. Справа указаны число чеков и доля в группе. Повторные единицы одного товара считаются один раз.',29,muted)
txt(90,1265,'Источник — синтетические чеки Twist Craft. Позиции дешевле 1 ₽ исключены.',27,muted)
im.resize((1650,1005),Image.Resampling.LANCZOS).save(root/'popularity.png')
