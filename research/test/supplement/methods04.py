"""Модели участника 04, commit a9a8731, строки 149–233."""
from collections import Counter,defaultdict
from itertools import combinations
from math import sqrt
K=3
class Stats:
    """Частоты товаров и пар по корзинам обучения (считаются один раз)."""

    def __init__(self, train):
        self.n = len(train)
        self.f = Counter()
        self.pair = defaultdict(Counter)
        for b in train:
            self.f.update(b)
            for x, y in combinations(b, 2):
                self.pair[x][y] += 1
                self.pair[y][x] += 1
        self.pop = sorted(self.f, key=lambda y: (-self.f[y], y))


def _rank(score, st):
    return sorted(score, key=lambda y: (-score[y], -st.f[y], y))


def build(method, train, item_cat, params, st=None):
    """Возвращает функцию rec(visible, k) -> список из <= k pn_id."""
    st = st or Stats(train)
    p = params

    def take(seq, visible, k, acc=None):
        out = list(acc or [])
        for y in seq:
            if len(out) == k:
                break
            if y not in visible and y not in out:
                out.append(y)
        return out

    def rules_score(visible):
        score = {}
        for x in visible:
            fx = st.f.get(x, 0)
            for y, n in st.pair.get(x, {}).items():
                if n < p["min_count"] or n * st.n <= p["min_lift"] * fx * st.f[y]:
                    continue
                conf = n / fx
                score[y] = max(score.get(y, 0), conf) if p["agg"] == "max" else score.get(y, 0) + conf
        return score

    if method == "popularity":
        return lambda visible, k=K: take(st.pop, visible, k)

    if method == "rules":
        return lambda visible, k=K: take(_rank(rules_score(visible), st), visible, k)

    if method == "item_similarity":
        def rec(visible, k=K):
            score = Counter()
            for x in visible:
                fx = st.f.get(x, 0)
                for y, n in st.pair.get(x, {}).items():
                    den = sqrt(fx * st.f[y]) if p["measure"] == "cosine" else fx + st.f[y] - n
                    score[y] += n / den * n / (n + p["shrink"]) if p["shrink"] else n / den
            return take(_rank(score, st), visible, k)
        return rec

    if method == "hybrid":
        cat = item_cat[p["level"]]
        by_cat = defaultdict(Counter)      # популярность товаров внутри категории
        cat_pair = defaultdict(Counter)    # категория видимого -> товары в тех же чеках
        for b in train:
            cs = {cat.get(x) for x in b}
            for x in b:
                by_cat[cat.get(x)][x] += 1
            if p["fill"] == "category_pairs":
                for c in cs:
                    cat_pair[c].update(b)

        def rec(visible, k=K):
            out = take(_rank(rules_score(visible), st), visible, k)
            if len(out) < k:
                aux = Counter()
                src = by_cat if p["fill"] == "same_category" else cat_pair
                for c in {cat.get(x) for x in visible}:
                    aux.update(src.get(c, {}))
                out = take(_rank(aux, st), visible, k, out)
            return take(st.pop, visible, k, out)
        return rec

    raise ValueError(method)
