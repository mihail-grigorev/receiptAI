import csv,os,sys,math,time
from collections import Counter,defaultdict
from itertools import combinations
from hashlib import sha256
from pathlib import Path
import numpy as np
from methods04 import build,Stats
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
def score(q,t,z,k):
 z=z[:k];r=[i for i,x in enumerate(z,1) if x in t];h=len(r)
 return dict(hit=int(h>0),precision=h/k,recall=h/len(t),f1=2*h/(k+len(t)),mrr=1/r[0] if r else 0,ndcg=sum(1/math.log2(i+1) for i in r)/sum(1/math.log2(i+1) for i in range(1,min(k,len(t))+1)),map=sum(j/i for j,i in enumerate(r,1))/min(k,len(t)),answer=int(bool(z)),full=int(len(z)==k))
metrics=[];detail=[];hits={};history=[];errors=[];tests=[]
for m,h in [(9,1),(10,1),(10,2)]:
 train=training(m);st=Stats(train);T=list(tasks(m,h))
 for name,par in P.items():
  rec=build(name,train,cats,par,st);Z=[rec(q,10) for q,t,n in T]
  assert all(len(set(z))==len(z) and not set(z)&q for z,(q,t,n) in zip(Z,T))
  for k in (1,3,5,10):
   A=[score(q,t,z,k) for (q,t,n),z in zip(T,Z)]
   row=dict(month=m,hidden=h,method=name,k=k,n=len(T),hits=sum(a['hit'] for a in A),**{key:np.mean([a[key] for a in A]) for key in A[0]})
   shown=Counter(x for z in Z for x in z[:k]);pairs=[cats['category_2'][x]!=cats['category_2'][y] for z in Z for x,y in combinations(z[:k],2)]
   row.update(coverage=len(shown)/len(st.f),sku=len(shown),catalog=len(st.f),diversity=np.mean(pairs) if pairs else '',novelty=sum(n*math.log2(len(train)/st.f[x]) for x,n in shown.items())/sum(shown.values()),cold=sum(not t.intersection(st.f) for q,t,n in T))
   metrics.append(row)
   if m==10 and h==1:
    v=np.array([a['hit'] for a in A]);hits[name,k]=v
    for lo,hi in [(2,2),(3,4),(5,9),(10,99)]:
     idx=[i for i,(_,_,n) in enumerate(T) if lo<=n<=hi]
     detail.append(dict(method=name,k=k,group=str(lo)+'–'+str(hi) if hi<99 else '10+',n=len(idx),hit=v[idx].mean()))
    if k==3:
     print(name,len(T),row['hits'],row['cold'],row['catalog'],row['sku'],row['answer'],row['full'])
     count=Counter(cats['category_1'][next(iter(t))] for q,t,n in T)
     for cat,num in count.most_common():
      ix=[i for i,(_,t,_) in enumerate(T) if cats['category_1'][next(iter(t))]==cat]
      errors.append(dict(method=name,category=cat,n=num,miss=num-int(v[ix].sum()),miss_rate=1-v[ix].mean()))
     for label,sub in [('all',train),('multi',[s for s in train if len(s)>1]),('price',[s for s in training(m,True) if s]),('price_multi',[s for s in training(m,True) if len(s)>1]),('no_large',[s for s in train if len(s)<10])]:
      fn=build(name,sub,cats,par);tests.append(dict(method=name,sample=label,train=len(sub),hit=np.mean([bool(t.intersection(fn(q,3))) for q,t,n in T])))
     for size in [300,1000,2000,len(train)]:
      fn=build(name,train[-size:],cats,par);history.append(dict(method=name,size=size,hit=np.mean([bool(t.intersection(fn(q,3))) for q,t,n in T])))
for file,rows in [('metrics',metrics),('segments',detail),('errors',errors),('history',history),('filters',tests)]:save(file,rows)
rng=np.random.default_rng(35);idx=rng.integers(0,len(T:=hits['hybrid',3]),size=(3000,len(T)));ci=[]
for a,c in combinations(P,2):
 for k in [1,3]:
  v=hits[c,k]-hits[a,k];lo,hi=np.quantile(v[idx].mean(axis=1),[.025,.975]);ci.append(dict(base=a,method=c,k=k,delta=v.mean(),low=lo,high=hi,wins=sum(v>0),losses=sum(v<0)))
save('intervals',ci)
assert [r['hits'] for r in metrics if r['month']==9 and r['k']==3]==[44,69,61,69]
