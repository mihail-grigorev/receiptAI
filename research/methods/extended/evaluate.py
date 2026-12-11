from __future__ import annotations

import csv
import datetime as dt
import heapq
import math
import re
import sys
import time
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import median

import numpy as np
from pyxlsb import open_workbook

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
RESULTS.mkdir(exist_ok=True)
K = 3

def save(name, rows):
    with (RESULTS / (name + '.csv')).open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def load(path):
    receipts, months, prices, metadata = defaultdict(set), {}, {}, {}
    dedup = set()
    with open_workbook(str(path)) as workbook, workbook.get_sheet(1) as sheet:
        for index, row in enumerate(sheet.rows()):
            values = tuple(cell.v for cell in row)
            if index == 0:
                assert values[:2] == ('receipt_id', 'pn_id_external')
                continue
            if values[11] != 'Приход' or values in dedup:
                continue
            dedup.add(values)
            receipt, sku, name, category, subcategory = values[:5]
            receipts[receipt].add(sku)
            months[receipt] = (dt.date(1899, 12, 30) + dt.timedelta(days=values[10])).month
            prices[receipt, sku] = min(prices.get((receipt, sku), math.inf), values[6])
            metadata[sku] = (name, subcategory or category)
    return receipts, months, prices, metadata

def family(name):
    name = re.sub(r'[\W_]+', ' ', name.lower().replace('ё','е')).strip()
    if name.startswith('лента атласная'):
        return 'лента атласная'
    if name.startswith('лента пластик'):
        return 'лента пластиковая'
    if name.startswith('роза '):
        return 'роза'
    if name.startswith('открытк'):
        return 'открытка'
    return name

class Model:
    def __init__(self, receipts, prices, metadata, clean=False, multi=False):
        self.freq = Counter()
        self.pairs = defaultdict(Counter)
        self.by_category = defaultdict(Counter)
        self.prices = defaultdict(list)
        self.meta = metadata
        self.n = 0
        for key, items in receipts:
            if clean:
                items = {x for x in items if prices[key, x] >= 1}
            if not items or (multi and len(items) < 2):
                continue
            self.n += 1
            self.freq.update(items)
            for x in items:
                self.prices[x].append(prices[key, x])
            for x, y in combinations(sorted(items), 2):
                self.pairs[x][y] += 1
                self.pairs[y][x] += 1
        self.pop = sorted(self.freq, key=lambda x: (-self.freq[x], x))
        for x in self.pop:
            self.by_category[metadata[x][1]][x] = self.freq[x]
        self.med = {x: median(values) for x, values in self.prices.items()}
        self.families = {x: family(name) for x, (name, _) in metadata.items()}

    def features(self, visible):
        rules, smooth, similarity, category = Counter(), Counter(), Counter(), Counter()
        for x in sorted(visible):
            for y, n in self.pairs.get(x, {}).items():
                if y in visible:
                    continue
                similarity[y] += n / math.sqrt(self.freq[x]*self.freq[y]) * n/(n+5)
                if n*self.n > self.freq[x]*self.freq[y]:
                    confidence = n/self.freq[x]
                    rules[y] += confidence
                    smooth[y] += confidence*n/(n+5)
        for group in sorted({self.meta[x][1] for x in visible}):
            category.update(self.by_category[group])
        return rules, smooth, similarity, category

    def recommend(self, visible, features, method):
        rules, smooth, similarity, category = features
        def rank(values):
            return heapq.nsmallest(K, (x for x in values if x not in visible),
                                    key=lambda x: (-values[x], -self.freq[x], x))
        def top(*sources):
            selected = []
            for source in sources:
                for x in source:
                    if x not in visible and x not in selected:
                        selected.append(x)
                        if len(selected) == K:
                            return selected
            return selected
        if method == 'popular':
            return top(self.pop)
        if method == 'rules':
            return rank(rules)
        if method == 'similarity':
            return rank(similarity)
        if method == 'rules_pop':
            return top(rank(rules), self.pop)
        if method == 'hybrid':
            return top(rank(rules), rank(category), self.pop)
        if method == 'smooth':
            return top(rank(smooth), rank(category), self.pop)
        weight, price_weight, diversify = method
        candidates = set(rules) | set(similarity) | set(rank(category)) | set(self.pop[:20])
        candidates -= visible
        normal = [max(values.values(), default=0) or 1 for values in (rules, similarity, category)]
        highest = self.freq[self.pop[0]]
        values = {x: (1-weight)*rules[x]/normal[0] + weight*similarity[x]/normal[1]
                  + .08*category[x]/normal[2] + .02*self.freq[x]/highest
                  + price_weight*min(1, math.log1p(self.med[x])/math.log1p(1000)) for x in candidates}
        if not diversify:
            return rank(values)
        selected, groups = [], Counter()
        while values and len(selected) < K:
            x = min(values, key=lambda x: (-(values[x]-.25*groups[self.families[x]]), -self.freq[x], x))
            selected.append(x)
            groups[self.families[x]] += 1
            del values[x]
        return selected

def tasks(receipts, months, month):
    for key in sorted(receipts):
        items = receipts[key]
        if months[key] == month and len(items) >= 2:
            target = min(items, key=lambda x: sha256((key+'|'+x).encode()).digest())
            yield items-{target}, target

def predictions(model, queries, definitions):
    answer = {name: [] for name, _ in definitions}
    for visible, target in queries:
        features = model.features(visible)
        for name, method in definitions:
            answer[name].append(model.recommend(visible, features, method))
    return answer

def metrics(model, queries, outputs):
    shown = Counter(x for z in outputs for x in z)
    ranks = [z.index(y)+1 if y in z else 0 for (_, y), z in zip(queries, outputs)]
    groups = [model.families[x] != model.families[y] for z in outputs for x,y in combinations(z,2)]
    tail = [i for i, (_, y) in enumerate(queries) if y in model.freq and y not in model.pop[:4]]
    cold = [i for i,(q,_) in enumerate(queries) if any(x not in model.freq for x in q)]
    n = len(queries)
    return dict(n=n, hits=sum(bool(r) for r in ranks), hit3=sum(bool(r) for r in ranks)/n,
                hit1=ranks.count(1)/n, mrr3=sum(1/r for r in ranks if r)/n,
                ndcg3=sum(1/math.log2(1+r) for r in ranks if r)/n,
                full=sum(len(z)==K for z in outputs)/n, coverage=len(shown)/len(model.freq),
                head_share=sum(value for _,value in shown.most_common(4))/max(1,sum(shown.values())),
                common_head_share=sum(shown[x] for x in model.pop[:4])/max(1,sum(shown.values())),
                cheap_share=sum(shown[x] for x in shown if model.med[x]<1)/max(1,sum(shown.values())),
                family_diversity=sum(groups)/len(groups) if groups else '',
                median_offer_price=median(model.med[x] for z in outputs for x in z) if shown else '',
                non_top4_n=len(tail), non_top4_hit3=sum(bool(ranks[i]) for i in tail)/len(tail) if tail else '',
                cold_input_n=len(cold), cold_input_hit3=sum(bool(ranks[i]) for i in cold)/len(cold) if cold else '',
                cold_target_n=sum(y not in model.freq for _,y in queries))

def main():
    baskets, months, prices, metadata = load(sys.argv[1])
    def fit(month, clean=False, multi=False):
        return Model([(k,v) for k,v in baskets.items() if months[k]<month], prices,metadata,clean,multi)
    grid = [(w,p,d) for w in (.25,.5,.75,1.) for p in (0.,.04) for d in (False,True)]
    names = [(str(i), hp) for i,hp in enumerate(grid)]
    monthrows, selection, intervals, errors = [],[],[],[]
    for month in range(6,11):
        start=time.perf_counter()
        clean=fit(month,True)
        if month > 6:
            cv=list(tasks(baskets,months,month-1))
            cv_model=fit(month-1,True)
            possible=predictions(cv_model,cv,names)
            scores=[metrics(cv_model,cv,possible[str(i)]) for i in range(len(grid))]
            chosen=max(range(len(grid)),key=lambda i:(scores[i]['hit3'],scores[i]['ndcg3'], -i))
            selection.extend(dict(test_month=month, validation_month=month-1, selected=int(i==chosen),
                                  similarity_weight=w, price_weight=p, family_penalty=int(d), **scores[i])
                             for i,(w,p,d) in enumerate(grid))
        else:
            chosen=0
        w,p,d=grid[chosen]
        original=fit(month)
        multi=fit(month,True,True)
        queries=list(tasks(baskets,months,month))
        stages=[(original,[(s,s) for s in ('popular','rules','similarity','rules_pop','hybrid')]),
                (clean,[('clean_popular','popular'),('clean_rules_pop','rules_pop'),('clean_hybrid','hybrid'),('clean_smooth','smooth'),
                        ('rank_plain',(w,0,False)),('rank_price',(w,.04,False)),('rank_family',(w,0,True)),('rank_tuned',(w,p,d))]),
                (multi,[('multi_hybrid','hybrid')])]
        all_hits={}
        for model,variants in stages:
            outputs=predictions(model,queries,variants)
            for name,method in variants:
                z=outputs[name]
                row=dict(month=month,method=name,train_receipts=model.n,train_skus=len(model.freq),**metrics(model,queries,z))
                monthrows.append(row)
                all_hits[name]=np.array([y in rec for (_,y),rec in zip(queries,z)],dtype=int)
                if month==10:
                    for group,idx in [('2',[i for i,(q,y) in enumerate(queries) if len(q)==1]),
                        ('3–4',[i for i,(q,y) in enumerate(queries) if 2<=len(q)<=3]),
                        ('5–9',[i for i,(q,y) in enumerate(queries) if 4<=len(q)<=8]),
                        ('10+',[i for i,(q,y) in enumerate(queries) if len(q)>=9])]:
                        errors.append(dict(method=name,group=group,n=len(idx),hit3=all_hits[name][idx].mean()))
        rng=np.random.default_rng(35)
        sample=rng.integers(0,len(queries),size=(3000,len(queries)))
        for method,base in [('hybrid','rules_pop'),('clean_hybrid','hybrid'),('multi_hybrid','clean_hybrid'),
                            ('rank_tuned','clean_hybrid'),('rank_price','rank_plain'),('rank_family','rank_plain')]:
            delta=all_hits[method]-all_hits[base]
            lo,hi=np.quantile(delta[sample].mean(axis=1),[.025,.975])
            intervals.append(dict(month=month,method=method,base=base,n=len(queries),delta=delta.mean(),low=lo,high=hi,
                                  wins=int(sum(delta>0)),losses=int(sum(delta<0))))
        print(month,len(queries),grid[chosen],round(time.perf_counter()-start,1),flush=True)
    save('monthly_metrics',monthrows)
    save('validation_grid',selection)
    save('paired_intervals',intervals)
    save('basket_segments_october',errors)
    save('summary', [dict(method=name,months=5,**{
       'macro_'+key:np.mean([r[key] for r in monthrows if r['method']==name])
       for key in ('hit3','hit1','ndcg3','full','coverage','head_share','common_head_share','cheap_share','median_offer_price')})
       for name in dict.fromkeys(r['method'] for r in monthrows)])

if __name__ == '__main__':
    main()
