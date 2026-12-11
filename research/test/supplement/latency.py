from methods04 import build
import csv,time,numpy as np
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import os
os.chdir(Path(__file__).parent)

b=defaultdict(set);dates={};cats={'category_1':{},'category_2':{}};cheap=set()
for r in csv.DictReader(open('../../data/raw/baskets.csv',encoding='utf-8-sig')):
 k,x=r['receipt_id'],r['pn_id_external'];b[k].add(x);dates[k]=r['timestamp']
 cats['category_1'][x]=r['category_1'];cats['category_2'][x]=r['category_2'] if r['category_2']!='Не указано' else r['category_1']
 if r['price_lt_1']=='1':cheap.add((k,x))
P={'popularity':{},'rules':dict(min_count=1,min_lift=1.,agg='sum'),'item_similarity':dict(measure='cosine',shrink=5),'hybrid':dict(min_count=1,min_lift=1.,agg='sum',level='category_2',fill='same_category')}
def save(file,rows):
 with open(file+'.csv','w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def month(k):return int(dates[k][5:7])
def tasks(m,h):
 for k in sorted(b):
  if month(k)!=m or len(b[k])<=h:continue
  t=set(sorted(b[k],key=lambda x:sha256((k+'|'+x).encode()).digest())[:h])
  yield b[k]-t,t,len(b[k])
def training(m,filtering=False):
 return [{x for x in b[k] if not filtering or (k,x) not in cheap} for k in sorted(b,key=lambda k:(dates[k],k)) if month(k)<m]

train=[b[k] for k in sorted(b,key=lambda k:(dates[k],k)) if month(k)<10]
with open('latency.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['method','calls','p50_ms','p95_ms'])
 for name,par in P.items():
  fn=build(name,train,cats,par);q=[s for s,_,_ in tasks(10,1)]
  for s in q:fn(s,3)
  times=[]
  for i in range(3):
   for s in q:
    start=time.perf_counter_ns();fn(s,3);times.append((time.perf_counter_ns()-start)/1e6)
  w.writerow([name,len(times),*np.percentile(times,[50,95])])
