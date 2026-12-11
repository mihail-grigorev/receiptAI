"""python -m pip install pyxlsb==1.0.10
python research/data/prepare.py "path/to/Twist Craft.xlsb"
"""
from pathlib import Path
import sys,csv,datetime as dt
from pyxlsb import open_workbook
from collections import Counter,defaultdict
from itertools import permutations
from hashlib import sha256
root=Path(__file__).resolve().parent
out=root/'raw'
out.mkdir(exist_ok=True)
with open_workbook(sys.argv[1]) as f:
 with f.get_sheet(1) as sh:
  header,*rows=[tuple(c.v for c in row) for row in sh.rows()]
assert header[0:2]==('receipt_id','pn_id_external')
sales=[a for a in rows if a[11]=='Приход']
assert all(a[0] and a[1] and a[5]>0 and a[6]>0 and abs(a[5]*a[6]-a[7])<=.01 for a in sales)
b=defaultdict(set);dates={};lines=defaultdict(list);meta={}
for a in sales:
 k,x=a[:2]; t=dt.datetime(1899,12,30)+dt.timedelta(days=a[10])
 assert dates.setdefault(k,t)==t
 b[k].add(x); lines[k,x].append(a)
 m=(a[2],a[3],a[4] or 'Не указано')
 assert meta.setdefault(x,m)==m
def write(file,head,records):
 with file.open('w',encoding='utf-8-sig',newline='') as h:
  w=csv.writer(h);w.writerow(head);w.writerows(records)
def split(k):return {9:'validation',10:'test'}.get(dates[k].month,'train')
def clean():
 for k in sorted(b,key=lambda k:(dates[k],k)):
  for x in sorted(b[k]):
   a=lines[k,x]
   yield (k,x,*meta[x],dates[k].isoformat(timespec='seconds'),split(k),int(min(r[6] for r in a)<1),int(len(b[k])>=10),int(min(r[6] for r in a)>=1),len(a),len(a)-len(set(a)))
write(out/'baskets.csv',['receipt_id','pn_id_external','product_name_cleaned','category_1','category_2','timestamp','split','price_lt_1','basket_ge_10','keep_price','source_rows','exact_repeats'],clean())
summary=[]
for m in range(5,11):
 v=[s for k,s in b.items() if dates[k].month==m]
 summary.append([m,len(v),sum(map(len,v)),sum(len(s)>1 for s in v),sum(len(s)>=10 for s in v)])
write(root/'summary.csv',['month','receipts','unique_lines','multi','large'],summary)
print(summary)
print(len(rows),len(sales),len(set(sales)),len(lines),len(b),len(meta),sum(a[6]<1 for a in sales),len({a[0] for a in sales if a[6]<1}),sum(not a[4] for a in sales))
print('low',Counter(a[2] for a in sales if a[6]<1).most_common(3))
print('unknown',sum(a[4]==None for a in sales),sum(len(s)*(len(s)-1)//2 for s in b.values() if len(s)>=10),sum(len(s)*(len(s)-1)//2 for s in b.values()))
def check(mode):
 f=Counter();p=defaultdict(Counter)
 for k,s in b.items():
  if split(k)!='train' or (mode in ('small','both') and len(s)>=10):continue
  if mode in ('price','both') or '_' in mode:s={x for x in s if min(a[6] for a in lines[k,x])>=1}
  if mode.startswith('rules_') and len(s)<2:continue
  f.update(s)
  for x,y in permutations(s,2):p[x][y]+=1
 freq={'rank_all':total,'rank_single':one,'rank_multi':many,'rules_all':total,'rules_single':one}.get(mode,f) if '_' in mode else f
 pop=sorted(freq,key=lambda x:(-freq[x],x)); n=hit=0;catalog=set()
 for k,s in b.items():
  if split(k)!='validation' or len(s)<2:continue
  y=min(s,key=lambda x:sha256((k+'|'+x).encode()).digest());q=s-{y};scores={}
  if mode!='popular' and not mode.startswith('rank_'):
   for x in q:
    for z,c in p[x].items():
     if c>=2 and z not in q:scores[z]=max(scores.get(z,0),c/f[x])
  top=sorted(scores,key=lambda z:(-scores[z],-f[z],z))[:3]
  for x in pop:
   if len(top)==3:break
   if x not in q and x not in top:top.append(x)
  n+=1;hit+=int(y in top);catalog.update(top)
 return mode,n,hit,round(100*hit/n,2),len(catalog),len(freq)
res=[check(m) for m in ('popular','full','small','price','both')]
print(res)
write(root/'validation.csv',['mode','checks','hits','hit_at_3_pct','recommended_skus','training_skus'],res)

fields=['receipt_id','pn_id_external','product_name_cleaned','category_1','category_2','timestamp']
training=[v[:6] for v in clean() if v[6]=='train' and v[9]]
sizes=Counter(v[0] for v in training)
single=[v for v in training if sizes[v[0]]==1]
multi=[v for v in training if sizes[v[0]]>=2]
assert len(single)+len(multi)==len(training)
assert not {v[0] for v in single}&{v[0] for v in multi}
for name,group in [('train',multi),('train_single',single),('train_all',training)]:
 write(out/(name+'.csv'),fields,group)
 print(name,len(group),len(set(v[0] for v in group)),len(set(v[1] for v in group)))
one,many,total=[Counter(v[1] for v in group) for group in (single,multi,training)]
natural=Counter(v[1] for v in single if len(b[v[0]])==1)
print('original singles',sum(natural.values()))
ids=sorted(total,key=lambda x:(-one[x],-total[x],x))
write(root/'popularity.csv',['pn_id_external','product_name_cleaned','single_receipts','original_single','multi_receipts','all_receipts','single_pct','multi_pct','all_pct'],((x,meta[x][0],one[x],natural[x],many[x],total[x],round(100*one[x]/len(single),3),round(100*many[x]/(len(sizes)-len(single)),3),round(100*total[x]/len(sizes),3)) for x in ids))
variants=[check(mode) for mode in ['rank_all','rank_single','rank_multi','rules_multi','rules_all','rules_single']]
print(variants)
write(root/'split_validation.csv',['mode','checks','hits','hit_at_3_pct','recommended_skus','frequency_skus'],variants)
