from pyxlsb import open_workbook
from collections import Counter,defaultdict
from hashlib import sha256
import sys
with open_workbook(sys.argv[1]) as f:
 with f.get_sheet(1) as sh:
  r=[[c.v for c in row] for row in sh.rows()]
import datetime as dt
b=defaultdict(set); d={}
for a in r[1:]:
 if a[11]=='Приход':
  b[a[0]].add(a[1]);d[a[0]]=dt.date(1899,12,30)+dt.timedelta(days=a[10])

freq=Counter(x for k,v in b.items() if d[k].month in (5,6,7,8) for x in v)
rank=sorted(freq,key=lambda x:(-freq[x],x))
hits=[]
for k,v in b.items():
 if d[k].month!=9 or len(v)<2:continue
 target=min(v,key=lambda x:sha256((k+'|'+x).encode()).digest())
 top=[x for x in rank if x not in v-{target}][:3]
 hits.append(target in top)
print(len(b),sum(len(v)>1 for v in b.values()),sum(hits),len(hits),sum(hits)/len(hits))
