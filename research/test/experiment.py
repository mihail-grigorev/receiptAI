from pathlib import Path
from struct import unpack_from as u
from zipfile import ZipFile
from collections import Counter,defaultdict
d=Path.home()/'Downloads'
z=ZipFile(d/'Twist Craft.xlsb')
def records(file):
 b=z.read('xl/'+file+'.bin');i=0
 while i<len(b):
  t=b[i];i+=1
  if t>=128:t+=128*(b[i]-1);i+=1
  n=j=0
  while True:
   v=b[i];i+=1;n+=(v&127)<<j;j+=7
   if v<128:break
  yield t,b[i:i+n];i+=n
def num(b,p=0):return u('<I',b,p)[0]
def st(b,p):return b[p+4:p+4+2*num(b,p)].decode('utf-16le')
ss=[st(b,1) for t,b in records('sharedStrings') if t==19]
rows=[]
for t,b in records('worksheets/sheet1'):
 if t==0:rows.append({})
 if t in (2,4,5,6,7,9):
  if t==2:
   v=num(b,8);x=(u('<i',b,8)[0]>>2 if v&2 else u('<d',b'\0'*4+int(v&~3).to_bytes(4,'little'))[0])/(100 if v&1 else 1)
  elif t==7:x=ss[num(b,8)]
  elif t==6:x=st(b,8)
  elif t==4:x=b[8]
  else:x=u('<d',b,8)[0]
  rows[-1][num(b)]=x
import openpyxl,numpy as np
from datetime import datetime,timedelta
from itertools import permutations
from math import sqrt
w=openpyxl.load_workbook(d/'Анализ_чеков_цветочного_магазина.xlsx',data_only=True)
items=[r for r in w.worksheets[1].values if isinstance(r[0],int)]
g={r[1]:r[2] for r in items}
B=defaultdict(set);times={};net=0
for r in rows[1:]:
 net+=r[7]*(1 if r[11]=='Приход' else -1)
 if r[11]=='Приход':
  B[r[0]].add(r[2]);times[r[0]]=r[10]
assert len(g)==882 and all(b<=g.keys() for b in B.values())
assert all(sum(r[1] in b for b in B.values())==r[5] for r in items)
D=sorted((times[k],sorted(b)) for k,b in B.items())
def date(x):return (datetime(1899,12,30)+timedelta(days=x)).strftime('%d.%m.%Y %H:%M')
a,b=int(.7*len(D)),int(.85*len(D))
assert D[a-1][0]<D[a][0] and D[b-1][0]<D[b][0]
print(net,len(D),[ (len(v),date(v[0][0]),date(v[-1][0]),sum(len(x)>1 for t,x in v)) for v in [D[:a],D[a:b],D[b:]]])
def model(train):
 f=Counter();p=defaultdict(Counter);groups=defaultdict(Counter)
 for _,s in train:
  f.update(s)
  for x,y in permutations(s,2):p[x][y]+=1
  for c in set(map(g.get,s)):groups[c].update(s)
 pop=sorted(f,key=lambda y:(-f[y],y))
 def rec(q,m,exclude):
  rules={};cf=Counter();aux=Counter()
  for x in q:
   for y,n in p[x].items():
    cf[y]+=n/sqrt(f[x]*f[y])
    if n>=m and n*len(train)>f[x]*f[y]:
     rules[y]=max(rules.get(y,0),n/f[x])
   aux.update(groups[g[x]])
  def rank(h):return sorted(h,key=lambda y:(-h[y],-f[y],y))
  def take(seq):return list(dict.fromkeys(y for y in seq if y not in q and g[y] not in exclude))[:3]
  r=take(rank(rules))
  return [take(pop),r,take(rank(cf)),take(r+rank(aux)+pop)]
 return rec,f
ex={c for c in g.values() if c.startswith(('Упаковка','Флористические'))}
def run(tr,te,m,mode='all'):
 rec,f=model(tr);out=[];n=0;cold=0
 for _,s in te:
  res=[]
  if len(s)<2:continue
  for y in s:
   q=[x for x in s if x!=y]
   if mode=='new' and all(f[x] for x in q):continue
   if mode=='clean' and g[y] in ex:continue
   cold+=int(not f[y]);n+=1
   res.append([[int(y in z[:1]),int(y in z),1/(1+z.index(y)) if y in z else 0,int(bool(z)),int(len(z)==3)] for z in rec(q,m,ex if mode=='clean' else set())])
  if res:out.append(np.mean(res,axis=0))
 return np.array(out),n,cold
def stats(A):
 delta=A[:,1:,1]-A[:,0:1,1]
 rng=np.random.default_rng(35)
 return np.percentile([delta[rng.integers(len(A),size=len(A))].mean(0) for _ in range(3000)],[2.5,97.5],axis=0).T*100
scores={m:run(D[:a],D[a:b],m)[0][:,1,1].mean() for m in [2,5,10]}
m=max(scores,key=scores.get);print(scores)
results={}
for mode,size in [('all',b),('clean',b),('new',b),('all',300),('all',1000)]:
 A,n,cold=run(D[b-size:b],D[b:],m,mode)
 results[mode,size]=A
 print(mode,size,len(A),n,cold,(100*A.mean(0)).round(2),stats(A).round(2))
