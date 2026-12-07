"""Участник 04 · сравнение методов рекомендаций на сентябре.

Протокол (research/README.md):
  * корзина — уникальные pn_id_external по receipt_id, только операция «Приход»;
  * обучение — май–август, подбор параметров — сентябрь;
  * в каждом чеке сентября с >= 2 разными товарами скрыт один товар
    по правилу baseline.py (минимум sha256(receipt_id|pn_id));
  * видимые товары исключаются из выдачи, новые скрытые товары остаются
    в знаменателе;
  * Hit@K — доля чеков, где скрытый товар в первых K;
  * охват — доля разных рекомендованных позиций среди товаров обучения.
Октябрь здесь не читается вообще: строки октября отбрасываются при загрузке.

Запуск из корня репозитория:
    python -m pip install pyxlsb==1.0.10
    python research/methods/compare.py "raw/Twist Craft.xlsb"

Результат: research/methods/validation.csv, research/methods/parameters.json
и сводка в консоли. Для 05 модели доступны как функции:
    from compare import load, build
    rec = build("hybrid", train_baskets, item_cat, params)
    rec(visible_items, k=3) -> список pn_id
"""
import csv
import datetime as dt
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN_MONTHS = (5, 6, 7, 8)
VALID_MONTH = 9
TEST_MONTH = 10  # не используется для подбора
K = 3
BOOT = 3000
SEED = 35

# Сетка параметров: всё, что перебирается на сентябре.
GRID = {
    "popularity": [{}],
    "rules": [
        {"min_count": m, "min_lift": l, "agg": a}
        for m in (1, 2, 3, 5, 10)
        for l in (1.0, 1.5, 2.0)
        for a in ("max", "sum")
    ],
    "item_similarity": [
        {"measure": s, "shrink": h}
        for s in ("cosine", "jaccard")
        for h in (0, 5, 20)
    ],
    "hybrid": [
        {"min_count": m, "min_lift": 1.0, "agg": a, "level": lv, "fill": f}
        for m in (1, 2, 3, 5)
        for a in ("max", "sum")
        for lv in ("category_1", "category_2")
        for f in ("same_category", "category_pairs")
    ],
}
NAMES = {
    "popularity": "Популярность",
    "rules": "Ассоциативные правила",
    "item_similarity": "Сходство товаров по корзинам",
    "hybrid": "Гибрид: правила + категории + популярность",
}


# ---------------------------------------------------------------- данные
def _rows(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":  # для проверки скрипта без книги
        with open(path, encoding="utf-8-sig", newline="") as f:
            yield from csv.reader(f)
        return
    from pyxlsb import open_workbook
    with open_workbook(str(path)) as wb, wb.get_sheet(1) as sh:
        for row in sh.rows():
            yield [c.v for c in row]


def _date(v):
    if isinstance(v, (int, float)):
        return dt.date(1899, 12, 30) + dt.timedelta(days=float(v))
    s = str(v).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d",
                "%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M", "%d.%m.%Y"):
        try:
            return dt.datetime.strptime(s[:19], fmt).date()
        except ValueError:
            pass
    return dt.date(1899, 12, 30) + dt.timedelta(days=float(s))


def load(path):
    """Корзины продаж мая–сентября (октябрь отбрасывается) и справочники."""
    it = _rows(path)
    head = [str(h or "").strip().lower() for h in next(it)]

    def col(name, fallback):
        return head.index(name) if name in head else fallback

    c_r, c_i = col("receipt_id", 0), col("pn_id_external", 1)
    c_n = col("product_name_cleaned", 2)
    c_d, c_o = col("req_doc_date_time", 10), col("operation_type", 11)
    c_c1, c_c2 = col("category_1", None), col("category_2", None)

    baskets, month, names = defaultdict(set), {}, {}
    cat = {"category_1": {}, "category_2": {}}
    for a in it:
        if len(a) <= max(c_r, c_i, c_d, c_o) or a[c_o] != "Приход":
            continue
        m = _date(a[c_d]).month
        if m == TEST_MONTH:
            continue
        r, i = str(a[c_r]), str(a[c_i])
        baskets[r].add(i)
        month[r] = m
        names.setdefault(i, str(a[c_n] or i))
        for key, c in (("category_1", c_c1), ("category_2", c_c2)):
            if c is not None and a[c] not in (None, ""):
                cat[key].setdefault(i, str(a[c]))
    if not cat["category_1"]:
        sys.exit("В книге не найден столбец category_1: гибрид без категорий невозможен.")
    for key in cat:  # пропуск category_2 (1 товар) — берём категорию верхнего уровня
        if key == "category_2":
            for i, c in cat["category_1"].items():
                cat[key].setdefault(i, c)
    return baskets, month, names, cat


def split(baskets, month):
    train = [b for r, b in baskets.items() if month[r] in TRAIN_MONTHS]
    tasks = []
    for r, b in sorted(baskets.items()):
        if month[r] != VALID_MONTH or len(b) < 2:
            continue
        target = min(b, key=lambda x: sha256((r + "|" + x).encode()).digest())
        tasks.append((r, b - {target}, target))
    return train, tasks


# ---------------------------------------------------------------- модели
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


# ---------------------------------------------------------------- оценка
def evaluate(rec, tasks, st):
    rows, shown = [], set()
    for r, visible, target in tasks:
        top = rec(visible)
        shown.update(top)
        pos = top.index(target) + 1 if target in top else 0
        rows.append((r, visible, target, top, pos))
    n = len(rows)
    h1 = sum(x[4] == 1 for x in rows)
    h3 = sum(1 <= x[4] <= K for x in rows)
    mrr = sum(1 / x[4] for x in rows if x[4]) / n
    return {
        "n": n, "hits1": h1, "hits3": h3,
        "hit1": h1 / n, "hit3": h3 / n, "mrr3": mrr,
        "coverage": len(shown & st.f.keys()) / len(st.f),
        "full_lists": sum(len(x[3]) == K for x in rows) / n,
        "cold_targets": sum(x[2] not in st.f for x in rows),
    }, rows


def paired_boot(a, b, seed=SEED, reps=BOOT):
    """95% интервал разницы Hit@3 (b - a) по чекам, парный бутстрэп."""
    d = [(1 <= y[4] <= K) - (1 <= x[4] <= K) for x, y in zip(a, b)]
    rng, n = random.Random(seed), len(d)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return sum(d) / n, means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def git_version():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=HERE, text=True).strip()
    except Exception:
        return "unknown"


def main(path):
    baskets, month, names, item_cat = load(path)
    train, tasks = split(baskets, month)
    st = Stats(train)
    print(f"Чеков продаж май–сентябрь: {len(baskets)}; обучение: {len(train)}; "
          f"проверок в сентябре: {len(tasks)}; товаров в обучении: {len(st.f)}")

    table, best = [], {}
    for method, grid in GRID.items():
        for params in grid:
            m, rows = evaluate(build(method, train, item_cat, params, st), tasks, st)
            table.append({"method": method, "params": json.dumps(params, ensure_ascii=False), **m})
            key = (m["hit3"], m["mrr3"], m["coverage"])
            if method not in best or key > best[method][0]:
                best[method] = (key, params, m, rows)

    out_csv = HERE / "validation.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        cols = ["method", "params", "n", "hits1", "hits3", "hit1", "hit3", "mrr3",
                "coverage", "full_lists", "cold_targets", "selected"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for t in table:
            sel = json.dumps(best[t["method"]][1], ensure_ascii=False) == t["params"]
            w.writerow({**{k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()},
                        "selected": int(sel)})

    base_rows = best["popularity"][3]
    summary = {}
    print(f"\n{'Метод':32} {'Hit@1':>7} {'Hit@3':>7} {'MRR@3':>7} {'Охват':>7}  Δ Hit@3 к популярности [95% ДИ]")
    for method, (_, params, m, rows) in best.items():
        d, lo, hi = paired_boot(base_rows, rows)
        summary[method] = {"params": params, **{k: m[k] for k in ("n", "hits1", "hits3")},
                           "hit1": round(m["hit1"], 4), "hit3": round(m["hit3"], 4),
                           "mrr3": round(m["mrr3"], 4), "coverage": round(m["coverage"], 4),
                           "delta_hit3_vs_popularity": [round(d, 4), round(lo, 4), round(hi, 4)]}
        print(f"{NAMES[method]:32} {m['hit1']:7.2%} {m['hit3']:7.2%} {m['mrr3']:7.4f} "
              f"{m['coverage']:7.2%}  {d*100:+.2f} п.п. [{lo*100:+.2f}; {hi*100:+.2f}]")
    print(f"\nКонтроль: популярность {best['popularity'][2]['hits3']} из "
          f"{best['popularity'][2]['n']} (baseline.py: 44 из 419, 10,50 %)")

    params_out = {
        "base_commit": git_version(),  # коммит, от которого запущен скрипт
        "compare_py_sha256": sha256(Path(__file__).read_bytes()).hexdigest()[:12],
        "protocol": {"train_months": list(TRAIN_MONTHS), "valid_month": VALID_MONTH,
                     "final_fit_months": [5, 6, 7, 8, 9], "test_month": TEST_MONTH,
                     "k": K, "hidden_item": "min sha256(receipt_id|pn_id_external)",
                     "selection": "max Hit@3 на сентябре, затем MRR@3, затем охват",
                     "bootstrap": {"reps": BOOT, "seed": SEED}},
        "grid": GRID,
        "selected": {m: v["params"] for m, v in summary.items()},
        "september": summary,
    }
    (HERE / "parameters.json").write_text(json.dumps(params_out, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")

    # Примеры ошибок лучшего метода (без receipt_id: только состав корзины).
    top_method = max(best, key=lambda k: best[k][0])
    misses = [x for x in best[top_method][3] if not x[4]]
    print(f"\nЛучший на сентябре: {NAMES[top_method]}. Промахов: {len(misses)} из {len(tasks)}")
    cold = sum(x[2] not in st.f for x in misses)
    print(f"  из них скрытый товар не встречался в обучении: {cold}")
    worst = Counter(x[2] for x in misses).most_common(8)
    print("  чаще всего не угадан:")
    for i, n in worst:
        print(f"    {n:3} × {names.get(i, i)}")
    print("  примеры (видимая корзина → предложено | скрыто):")
    for r, vis, target, top, _ in sorted(misses, key=lambda x: sha256(x[0].encode()).digest())[:6]:
        v = ", ".join(sorted(names.get(x, x) for x in vis)[:4]) + (" …" if len(vis) > 4 else "")
        print(f"    [{v}] → {[names.get(x, x) for x in top]} | {names.get(target, target)}")
    print(f"\nСохранено: {out_csv.relative_to(HERE.parent.parent)}, research/methods/parameters.json")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit('Использование: python research/methods/compare.py "raw/Twist Craft.xlsb"')
    main(sys.argv[1])
