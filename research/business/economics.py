"""Экономика рекомендательной системы для Twist Craft (участник 06).

Запуск из корня репозитория:
    python -m pip install openpyxl==3.1.5
    python research/business/economics.py "context/Twist Craft.xlsb"

Принимает выгрузку чеков в CSV или XLSB (тогда нужен pyxlsb==1.0.10).
Считает измерения по чекам и собирает research/business/economics.xlsx:
измерения записаны числами, сценарии, чувствительность и пилот — формулами,
поэтому любое допущение можно поменять прямо в Excel.
"""
from __future__ import annotations

import csv
import json
import datetime as dt
import math
import statistics as st
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN_END = 10  # октябрь — итоговый тест: модель учится на мае–сентябре
K = 3
MONTHS = {5: 'Май', 6: 'Июнь', 7: 'Июль', 8: 'Август', 9: 'Сентябрь', 10: 'Октябрь'}


# ---------- загрузка ----------

def rows(path: Path):
    if path.suffix.lower() == '.xlsb':
        from pyxlsb import open_workbook
        with open_workbook(str(path)) as book, book.get_sheet(1) as sheet:
            for i, row in enumerate(sheet.rows()):
                v = [c.v for c in row]
                if i == 0:
                    continue
                v[10] = dt.datetime(1899, 12, 30) + dt.timedelta(days=v[10])
                yield v
    else:
        with path.open(encoding='utf-8-sig') as f:
            for x in csv.DictReader(f):
                v = list(x.values())
                v[5], v[6], v[7] = float(v[5]), float(v[6]), float(v[7])
                v[10] = dt.datetime.fromisoformat(v[10])
                yield v


def load(path: Path):
    baskets, month, price, meta = defaultdict(set), {}, {}, {}
    total, revenue, returns, seen = defaultdict(float), defaultdict(float), 0.0, set()
    for v in rows(path):
        key, sku, name, cat1, cat2 = v[:5]
        if v[11] != 'Приход':
            returns += v[7]
            continue
        t = tuple(map(str, v))
        if t in seen:  # как в research/methods: одинаковые строки считаем повтором
            continue
        seen.add(t)
        # Exact duplicate sales must not inflate monetary totals either.
        total[key] += v[7]
        revenue[v[10].month] += v[7]
        baskets[key].add(sku)
        month[key] = v[10].month
        price[key, sku] = min(price.get((key, sku), math.inf), v[6])
        meta[sku] = (name, cat2 or cat1, cat1)
    return baskets, month, price, meta, total, revenue, returns


# ---------- модель «правила + популярность» (как на слайде 7) ----------

class Model:
    def __init__(self, baskets, month, price, before):
        self.f, self.p, self.n = Counter(), defaultdict(Counter), 0
        prices = defaultdict(list)
        for k, items in baskets.items():
            if month[k] >= before:
                continue
            self.n += 1
            self.f.update(items)
            for x in items:
                prices[x].append(price[k, x])
            for a, b in combinations(sorted(items), 2):
                self.p[a][b] += 1
                self.p[b][a] += 1
        self.pop = sorted(self.f, key=lambda x: (-self.f[x], x))
        self.med = {x: st.median(v) for x, v in prices.items()}

    def recommend(self, visible, min_price=None):
        score = Counter()
        for x in sorted(visible):
            for y, c in self.p.get(x, {}).items():
                if y not in visible and c * self.n > self.f[x] * self.f[y]:
                    score[y] += c / self.f[x]
        out = []
        for y in sorted(score, key=lambda y: (-score[y], -self.f[y], y)) + self.pop:
            if y in visible or y in out:
                continue
            if min_price is not None and self.med[y] < min_price:
                continue
            out.append(y)
            if len(out) == K:
                break
        return out


def tasks(baskets, month, m):
    for k in sorted(baskets):
        items = baskets[k]
        if month[k] == m and len(items) >= 2:
            target = min(items, key=lambda x: sha256((k + '|' + x).encode()).digest())
            yield k, items - {target}, target


def evaluate(model, queries, min_price=None):
    hits, offered, hit_prices, zero, shown = 0, [], [], 0, Counter()
    examples, value = [], []
    for k, visible, target in queries:
        z = model.recommend(visible, min_price)
        for s in z:
            offered.append(model.med[s])
            shown[s] += 1
            zero += model.med[s] < 1
        value.append(model.med[target] if target in z else 0.0)
        if target in z:
            hits += 1
            hit_prices.append(model.med[target])
        examples.append((k, visible, target, z))
    return dict(n=len(queries), hits=hits, hit3=hits / len(queries),
                offer_median=st.median(offered), offer_mean=st.mean(offered),
                hit_price_mean=st.mean(hit_prices), zero_share=zero / len(offered),
                shown=shown, examples=examples, value=value)


# ---------- связки ----------

def flower(meta, sku):
    name, _, cat1 = meta[sku]
    word = name.split()[0].strip('.,')
    return word.capitalize() if cat1 == 'Цветы и растения' and word.isalpha() and len(word) > 3 else None


def pairs(baskets, month, meta, price, before, min_support=30):
    """Связки «вид цветка в чеке → конкретный товар» по чекам до месяца before."""
    f, p, items_f, n = Counter(), Counter(), Counter(), 0
    prices = defaultdict(list)
    for k, items in baskets.items():
        if month[k] >= before:
            continue
        n += 1
        fam = {flower(meta, x) for x in items} - {None}
        f.update(fam)
        items_f.update(items)
        for x in items:
            prices[x].append(price[k, x])
        for a in fam:
            for b in items:
                if flower(meta, b) != a:
                    p[a, b] += 1
    med = {x: st.median(v) for x, v in prices.items()}
    sold_later = {x for k, v in baskets.items() if month[k] >= before for x in v}
    out = []
    for (a, b), c in p.items():
        lift = c * n / (f[a] * items_f[b])
        if c >= min_support and lift > 1 and b in sold_later and med[b] >= 1:
            out.append(dict(a=a, b=b, support=c, base=f[a], conf=c / f[a], lift=lift, price=med[b],
                            value=c / f[a] * med[b]))
    return out, med


def check_pair(baskets, month, meta, a, b, m):
    with_a = [k for k, v in baskets.items() if month[k] == m and a in {flower(meta, x) for x in v}]
    return len(with_a), sum(b in baskets[k] for k in with_a)


# ---------- основной расчёт ----------

def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / 'context' / 'Twist Craft.xlsb'
    baskets, month, price, meta, total, revenue, returns = load(path)

    by_month = []
    for m in sorted(MONTHS):
        keys = [k for k in baskets if month[k] == m]
        by_month.append(dict(m=m, checks=len(keys), revenue=revenue[m],
                             avg=revenue[m] / len(keys), multi=sum(len(baskets[k]) > 1 for k in keys)))
    checks_month = st.mean(r['checks'] for r in by_month)
    avg_check = sum(total.values()) / len(total)
    sd_check = st.pstdev(total.values())
    q99 = sorted(total.values())[int(.99 * len(total))]
    sd_w = st.pstdev(min(v, q99) for v in total.values())
    multi_share = sum(len(v) > 1 for v in baskets.values()) / len(baskets)

    model = Model(baskets, month, price, TRAIN_END)
    oct_q = list(tasks(baskets, month, 10))
    base = evaluate(model, oct_q)
    clean = evaluate(model, oct_q, min_price=1)
    sep = evaluate(Model(baskets, month, price, 9), list(tasks(baskets, month, 9)))

    cand, med = pairs(baskets, month, meta, price, TRAIN_END)
    chosen, used = [], set()
    for key, label in [('conf', 'Самая надёжная'), ('value', 'Самая выгодная'), ('lift', 'Самая неочевидная')]:
        cand = [c for c in cand if check_pair(baskets, month, meta, c['a'], c['b'], 10)[0] >= 10]
        best = max((c for c in cand if c['b'] not in used and c['a'] not in used), key=lambda c: (c[key], c['support']))
        used |= {best['a'], best['b']}
        best['label'] = label
        best['oct'] = check_pair(baskets, month, meta, best['a'], best['b'], 10)
        chosen.append(best)

    # неудачная рекомендация: самая частая подсказка с нулевой ценой
    sold_oct = {x for k, v in baskets.items() if month[k] == 10 for x in v}
    free = max((s for s in base['shown'] if s not in sold_oct), key=base['shown'].get)
    last_month = max(month[k] for k, v in baskets.items() if free in v)
    example = next(e for e in base['examples'] if free in e[3] and e[2] not in e[3]
                   and len(e[1]) <= 3)

    oct_all = sum(month[k] == 10 for k in baskets)
    vals = base['value'] + [0.0] * (oct_all - len(base['value']))
    hint_sd = st.pstdev(vals)

    report = dict(hint_sd=hint_sd, by_month=by_month, checks_month=checks_month, avg_check=avg_check, sd=sd_check,
                  sd_w=sd_w, q99=q99, multi=multi_share, base=base, clean=clean, sep=sep,
                  chosen=chosen, free=free, last_month=last_month, free_n=base['shown'][free], example=example,
                  returns=returns, revenue_month=st.mean(r['revenue'] for r in by_month))
    write_xlsx(report, meta, model)
    save_summary(report, meta)
    print_summary(report, meta, model)


# ---------- Excel ----------

def write_xlsx(r, meta, model):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    head = Font(bold=True, color='FFFFFF')
    head_fill = PatternFill('solid', fgColor='7B3341')
    meas = PatternFill('solid', fgColor='E8F0E8')
    assume = PatternFill('solid', fgColor='FBEFD9')
    out_fill = PatternFill('solid', fgColor='F3E1DE')
    thin = Side(style='thin', color='D9CFC0')
    box = Border(top=thin, bottom=thin, left=thin, right=thin)
    wrap = Alignment(wrap_text=True, vertical='top')

    def table(ws, top, header, data, widths=None):
        for j, h in enumerate(header, 1):
            c = ws.cell(top, j, h)
            c.font, c.fill, c.alignment, c.border = head, head_fill, wrap, box
        for i, row in enumerate(data, top + 1):
            for j, v in enumerate(row, 1):
                c = ws.cell(i, j, v)
                c.alignment, c.border = wrap, box
        for j, w in enumerate(widths or [], 1):
            ws.column_dimensions[get_column_letter(j)].width = w

    # Параметры
    ws = wb.active
    ws.title = 'Параметры'
    ws['A1'] = 'Параметры модели. Зелёные — измерено по чекам скриптом economics.py, жёлтые — допущения (их проверяет пилот).'
    ws['A1'].font = Font(bold=True)
    params = [
        ('checks', 'Чеков продаж в месяц (среднее май–октябрь)', round(r['checks_month'], 1), 'чек', 'измерение', 'raw/Twist Craft: операция «Приход»'),
        ('avg_check', 'Средний чек', round(r['avg_check'], 2), '₽', 'измерение', 'raw/Twist Craft: сумма line_total / число чеков'),
        ('revenue', 'Выручка магазина в месяц (среднее)', round(r['revenue_month'], 0), '₽', 'измерение', 'raw/Twist Craft'),
        ('sd', 'Стандартное отклонение суммы чека', round(r['sd'], 1), '₽', 'измерение', 'raw/Twist Craft'),
        ('sd_w', 'То же после обрезки 1% самых крупных чеков', round(r['sd_w'], 1), '₽', 'измерение', f"обрезка на {r['q99']:.0f} ₽"),
        ('hit3', 'Hit@3 модели в октябре', round(r['base']['hit3'], 4), 'доля', 'измерение', f"{r['base']['hits']} из {r['base']['n']} чеков, обучение май–сентябрь"),
        ('p_med', 'Медианная цена предложенного товара', round(r['base']['offer_median'], 2), '₽', 'измерение', 'октябрь, все подсказки модели'),
        ('p_hit', 'Средняя цена угаданного товара', round(r['base']['hit_price_mean'], 2), '₽', 'измерение', 'октябрь, подсказки, которые совпали с покупкой'),
        ('free', 'Доля бесплатных подсказок (цена < 1 ₽)', round(r['base']['zero_share'], 4), 'доля', 'измерение', 'октябрь'),
        ('shown_s', 'Доля чеков, где флорист озвучил подсказку', None, 'доля', 'допущение', 'сценарии на листе «Сценарии»'),
        ('accept_s', 'Доля покупателей, принявших подсказку', None, 'доля', 'допущение', 'измеряет пилот; offline Hit@3 не ограничивает конверсию'),
        ('margin_s', 'Маржа на дополнительный товар', None, 'доля', 'допущение', 'наценка на аксессуары ~100% → маржа ~50%'),
        ('sec', 'Лишнее время флориста на чек', 3, 'сек', 'допущение', 'прочитать 3 строки на экране кассы'),
        ('hint_sd', 'σ выручки от товаров из подсказки на чек', round(r['hint_sd'], 1), '₽', 'измерение', 'октябрь: цена угаданного товара или 0, по всем чекам'),
        ('wage', 'Стоимость часа работы флориста', 350, '₽/ч', 'допущение', 'уточнить у магазина'),
    ]
    table(ws, 3, ['Код', 'Параметр', 'Значение', 'Ед.', 'Тип', 'Источник / обоснование'],
          [p[:6] for p in params], [10, 48, 14, 8, 12, 56])
    cell = {}
    for i, p in enumerate(params, 4):
        cell[p[0]] = f"Параметры!$C${i}"
        ws.cell(i, 5).fill = meas if p[4] == 'измерение' else assume
        if p[2] is None:
            ws.cell(i, 3, 'см. «Сценарии»')

    # Месяцы
    ws = wb.create_sheet('Месяцы')
    table(ws, 1, ['Месяц', 'Чеков', 'Выручка, ₽', 'Средний чек, ₽', 'Чеков с 2+ товарами', 'Доля 2+'],
          [[MONTHS[x['m']], x['checks'], round(x['revenue']), round(x['avg'], 1), x['multi'],
            f'=E{i}/B{i}'] for i, x in enumerate(r['by_month'], 2)], [12, 10, 14, 16, 20, 10])
    for i in range(2, 2 + len(r['by_month'])):
        ws.cell(i, 6).number_format = '0.0%'

    # Сценарии
    ws = wb.create_sheet('Сценарии')
    ws['A1'] = 'Примерная дополнительная выручка магазина. Меняйте жёлтые ячейки — остальное пересчитается.'
    ws['A1'].font = Font(bold=True)
    hdr = ['Показатель', 'Пессимистичный', 'Базовый', 'Оптимистичный', 'Тип', 'Комментарий']
    rows_ = [
        ('Чеков в месяц', f'={cell["checks"]}', f'={cell["checks"]}', f'={cell["checks"]}', 'измерение', ''),
        ('Доля чеков, где подсказка озвучена', .5, .7, .9, 'допущение', 'флорист занят / смотрит на экран'),
        ('Доля принявших подсказку', .02, .05, .10, 'допущение', 'независимое допущение; не выводится из offline Hit@3'),
        ('Цена добавленного товара, ₽', f'={cell["p_med"]}', f'={cell["p_hit"]}', 300, 'изм. / изм. / допущение',
         'пессим.: медиана подсказки; база: средняя цена угаданного; оптим.: подсказки без бесплатных и с учётом цены'),
        ('Маржа на добавленный товар', .4, .5, .6, 'допущение', ''),
        ('Подписка на приложение, ₽/мес', 990, 490, 0, 'допущение', 'оптимистичный — пилот бесплатно'),
        ('Принятых подсказок в месяц', '=B4*B5*B6', '=C4*C5*C6', '=D4*D5*D6', 'расчёт', ''),
        ('Доп. выручка, ₽/мес', '=B10*B7', '=C10*C7', '=D10*D7', 'расчёт', ''),
        ('Доп. валовая прибыль, ₽/мес', '=B11*B8', '=C11*C8', '=D11*D8', 'расчёт', ''),
        ('Время флориста, ₽/мес', f'=B4*B5*{cell["sec"]}/3600*{cell["wage"]}', f'=C4*C5*{cell["sec"]}/3600*{cell["wage"]}',
         f'=D4*D5*{cell["sec"]}/3600*{cell["wage"]}', 'расчёт', ''),
        ('Остаток, ₽/мес', '=B12-B9-B13', '=C12-C9-C13', '=D12-D9-D13', 'расчёт', 'валовая прибыль − подписка − время; прочие затраты не учтены'),
        ('Остаток, ₽/год', '=B14*12', '=C14*12', '=D14*12', 'расчёт', ''),
        ('Доп. выручка к выручке магазина', f'=B11/{cell["revenue"]}', f'=C11/{cell["revenue"]}', f'=D11/{cell["revenue"]}', 'расчёт', ''),
        ('Прирост среднего чека, ₽', '=B11/B4', '=C11/C4', '=D11/D4', 'расчёт', 'нужно для расчёта пилота'),
        ('Окупается ли подписка', '=IF(B14>0,"да","нет")', '=IF(C14>0,"да","нет")', '=IF(D14>0,"да","нет")', 'расчёт', ''),
    ]
    table(ws, 3, hdr, rows_, [36, 16, 16, 16, 22, 60])
    for i, row in enumerate(rows_, 4):
        kind = row[4]
        for j in (2, 3, 4):
            c = ws.cell(i, j)
            c.fill = assume if 'допущ' in kind and not (j < 4 and 'изм' in kind) else (out_fill if kind == 'расчёт' else meas)
            c.number_format = '0%' if i in (5, 6, 8) else ('0.0%' if i == 16 else ('0.00' if i == 17 else '# ##0'))
    for j in (2, 3, 4):
        ws.cell(7, j).number_format = '# ##0.00'

    # Чувствительность
    ws = wb.create_sheet('Чувствительность')
    ws['A1'] = 'Доп. выручка в месяц (₽) при доле озвученных подсказок из базового сценария'
    ws['A1'].font = Font(bold=True)
    ws['A3'] = 'Принятие ↓ / цена →'
    prices_ = [25, 75, 155, 300, 500, 1000]
    accepts = [.01, .02, .05, .08, .10, .12]
    for j, p in enumerate(prices_, 2):
        ws.cell(3, j, p).font = Font(bold=True)
    for i, a in enumerate(accepts, 4):
        ws.cell(i, 1, a).number_format = '0%'
        for j in range(2, 2 + len(prices_)):
            col = get_column_letter(j)
            c = ws.cell(i, j, f'=Сценарии!$C$4*Сценарии!$C$5*$A{i}*{col}$3')
            c.number_format = '# ##0'
    ws.column_dimensions['A'].width = 22

    # Связки
    ws = wb.create_sheet('Связки')
    data = []
    for c in r['chosen']:
        n, h = c['oct']
        data.append([c['label'], c['a'], meta[c['b']][0], c['base'], c['support'], c['conf'], round(c['lift'], 2),
                     round(c['price'], 2), round(c['value'], 2), n, h, h / n if n else None])
    table(ws, 1, ['Связка', 'Если в чеке цветы', 'Предложить', 'Чеков с этими цветами (май–сент.)', 'Вместе', 'Уверенность',
                  'Lift', 'Цена предложения, ₽', 'Confidence × цена, не прирост выручки, ₽', 'Октябрь: чеков с этими цветами',
                  'Октябрь: вместе', 'Октябрь: уверенность'], data, [18, 40, 40, 14, 10, 12, 8, 14, 16, 14, 12, 14])
    for i in range(2, 2 + len(data)):
        ws.cell(i, 6).number_format = ws.cell(i, 12).number_format = '0%'
    k, visible, target, z = r['example']
    i = 3 + len(data)
    ws.cell(i, 1, 'Неудачная рекомендация').font = Font(bold=True)
    lines = [
        ('Товар', meta[r['free']][0]),
        ('Цена', f"{model.med[r['free']]:.2f} ₽ — фактически бесплатно"),
        ('Сколько раз модель его предложила в октябре', f"{r['free_n']} раз на {r['base']['n']} чеков"),
        ('Пример чека: видимые товары', '; '.join(meta[x][0] for x in sorted(visible))),
        ('Что на самом деле купили', meta[target][0]),
        ('Что предложила модель', '; '.join(f"{meta[x][0]} ({model.med[x]:.2f} ₽)" for x in z)),
        ('Последний месяц продаж', MONTHS[r['last_month']]),
        ('Почему это риск', 'Продаж товара в октябре не наблюдается; это не доказывает отсутствие на складе. '
                            'Нужен справочник наличия. При цене 0,01 ₽ ожидаемая денежная польза мала.'),
        ('Исправление', f"Справочник «что сейчас в продаже» (шаг 4 на схеме) и фильтр «цена ≥ 1 ₽»: Hit@3 {r['base']['hit3']:.1%} → {r['clean']['hit3']:.1%}, "
                        f"средняя цена подсказки {r['base']['offer_mean']:.0f} → {r['clean']['offer_mean']:.0f} ₽"),
    ]
    for j, (a, b) in enumerate(lines, i + 1):
        ws.cell(j, 1, a).alignment = wrap
        ws.cell(j, 2, b).alignment = wrap
        ws.merge_cells(start_row=j, start_column=2, end_row=j, end_column=6)

    # Пилот
    ws = wb.create_sheet('Пилот')
    ws['A1'] = 'Размер пилота: чеки случайно делятся 50/50 на «с подсказкой» (B) и «без» (A). α = 5%, мощность 80%.'
    ws['A1'].font = Font(bold=True)
    p_rows = [
        ('z(1−α/2)', '=NORMSINV(0.975)', ''),                                   # 4
        ('z(мощность)', '=NORMSINV(0.8)', ''),                                   # 5
        ('Ожидаемый прирост на чек (база), ₽', '=Сценарии!C17', 'из сценария'),  # 6
        ('Чеков в группе за месяц', '=Параметры!$C$4/2', ''),                    # 7
        ('МЕТРИКА 1. Выручка на чек (требование задания)', '', ''),              # 8
        ('σ суммы чека после обрезки 1%, ₽', f'={cell["sd_w"]}', 'измерение'),   # 9
        ('Нужно чеков в каждой группе', '=2*((B4+B5)*B9/B6)^2', 'формула для разницы двух средних'),  # 10
        ('Это месяцев пилота', '=B10/B7', 'эффект тонет в разбросе чеков'),     # 11
        ('Заметный прирост за 2 месяца, ₽', '=(B4+B5)*B9*SQRT(2/(2*B7))', 'меньший рост пилот не отличит от случайности'),  # 12
        ('МЕТРИКА 2. Выручка от товаров из подсказки на чек', '', 'касса пишет подсказки в обеих группах, в A — без показа'),  # 13
        ('σ этой выручки, ₽', f'={cell["hint_sd"]}', 'измерение'),               # 14
        ('Нужно чеков в каждой группе', '=2*((B4+B5)*B14/B6)^2', ''),           # 15
        ('Это месяцев пилота', '=B15/B7', ''),                                   # 16
        ('Заметный прирост за 2 месяца, ₽', '=(B4+B5)*B14*SQRT(2/(2*B7))', ''),  # 17
        ('МЕТРИКА 3. Доля принятых подсказок (только B)', '', ''),               # 18
        ('Ожидаемая доля принятия (база)', '=Сценарии!C6', 'допущение'),         # 19
        ('Озвученных подсказок за 2 месяца', '=2*B7*Сценарии!C5', ''),          # 20
        ('± полуширина 95% интервала', '=1.96*SQRT(B19*(1-B19)/B20)', 'достаточно, чтобы выбрать сценарий'),  # 21
    ]
    table(ws, 3, ['Величина', 'Значение', 'Комментарий'], p_rows, [56, 18, 56])
    for rr in (8, 13, 18):
        ws.cell(rr, 1).font = Font(bold=True)
        for j in (1, 2, 3):
            ws.cell(rr, j).fill = out_fill
    for rr, fmt in [(4, '0.00'), (5, '0.00'), (6, '0.00'), (7, '# ##0'), (9, '# ##0'), (10, '# ##0'), (11, '# ##0.0'),
                    (12, '# ##0'), (14, '# ##0'), (15, '# ##0'), (16, '# ##0.0'), (17, '# ##0'), (19, '0%'), (20, '# ##0'), (21, '0.0%')]:
        ws.cell(rr, 2).number_format = fmt

    # Эвотор
    ws = wb.create_sheet('Эвотор')
    ws['A1'] = 'Масштабирование — сценарий, не измеренный эффект. Число магазинов, подписка, конверсия и маржа — допущения.'
    ws['A1'].font = Font(bold=True)
    e_rows = [
        ('Цветочных магазинов-клиентов, подключивших приложение', 500, 'допущение'),
        ('Цена подписки, ₽/мес', '=Сценарии!C9', 'допущение'),
        ('Выручка приложения, ₽/год', '=B4*B5*12', 'расчёт'),
        ('Остаток одного магазина, ₽/мес (база)', '=Сценарии!C14', 'расчёт'),
        ('Остаток всех магазинов, ₽/год', '=B4*B7*12', 'расчёт'),
        ('Подписка / прибыль магазина от подсказок', '=B5/Сценарии!C12', 'расчёт — должно быть < 100%'),
    ]
    table(ws, 3, ['Показатель', 'Значение', 'Тип'], e_rows, [52, 18, 30])
    ws['B4'].fill = ws['B5'].fill = assume
    for rr in (5, 6, 7, 8):
        ws.cell(rr, 2).number_format = '# ##0'
    ws['B9'].number_format = '0%'

    wb.move_sheet('Сценарии', offset=-2)
    wb.active = 0
    wb.save(HERE / 'economics.xlsx')


def scenario(r, shown, accept, price_, margin, fee, sec=3, wage=350):
    n = r['checks_month']
    rev = n * shown * accept * price_
    net = rev * margin - fee - n * shown * sec / 3600 * wage
    return rev, net


def save_summary(r, meta):
    """Publish aggregates only; never export receipt IDs or individual baskets."""
    scenarios = []
    for label, args in [('Пессимистичный', (.5, .02, r['base']['offer_median'], .4, 990)),
                        ('Базовый', (.7, .05, r['base']['hit_price_mean'], .5, 490)),
                        ('Оптимистичный', (.9, .10, 300, .6, 0))]:
        rev, net = scenario(r, *args)
        scenarios.append(dict(name=label, shown=args[0], acceptance=args[1],
                              added_price=args[2], margin=args[3], subscription=args[4],
                              revenue_month=rev, net_month=net, net_year=net * 12))
    fields = ('n', 'hits', 'hit3', 'offer_median', 'offer_mean', 'hit_price_mean', 'zero_share')
    summary = dict(source='context/Twist Craft.xlsb; exact duplicate sales excluded from money totals',
                   model='rules + popularity fallback, not the neural ensemble',
                   checks_month=r['checks_month'], mean_receipt=r['avg_check'],
                   revenue_month=r['revenue_month'], sd_receipt=r['sd_w'],
                   hint_sd_offline_proxy=r['hint_sd'], months=r['by_month'],
                   base={k: r['base'][k] for k in fields},
                   price_filter={k: r['clean'][k] for k in fields},
                   scenarios=scenarios,
                   assumptions='Conversion is independent of offline Hit@3; no observed causal uplift.',
                   pairs_posthoc=[dict(trigger=x['a'], candidate=meta[x['b']][0],
                                       train_receipts=x['base'], train_joint=x['support'],
                                       confidence=x['conf'], lift=x['lift'], price=x['price'],
                                       october_receipts=x['oct'][0], october_joint=x['oct'][1])
                                  for x in r['chosen']])
    (HERE / 'measurements.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def print_summary(r, meta, model):
    b = r['base']
    print(f"чеков/мес {r['checks_month']:.1f}; средний чек {r['avg_check']:.2f}; выручка/мес {r['revenue_month']:.0f};"
          f" σ {r['sd']:.1f}; σ обр. {r['sd_w']:.1f}; 2+ товаров {r['multi']:.1%}; возвраты {r['returns']:.0f}")
    print(f"сентябрь Hit@3 {r['sep']['hit3']:.2%} ({r['sep']['hits']}/{r['sep']['n']})")
    print(f"октябрь Hit@3 {b['hit3']:.2%} ({b['hits']}/{b['n']}); цена подсказки мед {b['offer_median']:.2f} ср {b['offer_mean']:.1f};"
          f" угаданный {b['hit_price_mean']:.1f}; бесплатных {b['zero_share']:.1%}")
    c = r['clean']
    print(f"без бесплатных: Hit@3 {c['hit3']:.2%} ({c['hits']}); цена мед {c['offer_median']:.2f} ср {c['offer_mean']:.1f}; угаданный {c['hit_price_mean']:.1f}")
    for x in r['chosen']:
        print(f"{x['label']}: {x['a']} → {meta[x['b']][0]}: {x['support']}/{x['base']} = {x['conf']:.0%},"
              f" lift {x['lift']:.2f}, цена {x['price']:.2f}, октябрь {x['oct']}")
    print('провал:', meta[r['free']][0], r['free_n'], 'последний месяц', r['last_month'], 'пример', [meta[x][0][:30] for x in r['example'][1]], '→', meta[r['example'][2]][0][:30], [meta[x][0][:30] for x in r['example'][3]])
    for name, args in [('пессим', (.5, .02, b['offer_median'], .4, 990)), ('база', (.7, .05, b['hit_price_mean'], .5, 490)),
                       ('оптим', (.9, .10, 300, .6, 0))]:
        rev, net = scenario(r, *args)
        print(f"{name}: выручка {rev:.0f} ₽/мес ({rev / r['revenue_month']:.2%}), остаток после учтённых затрат {net:.0f} ₽/мес, {net * 12:.0f} ₽/год,"
              f" прирост чека {rev / r['checks_month']:.2f}")
    z = 1.959964 + 0.841621
    lift_base = scenario(r, .7, .05, b['hit_price_mean'], .5, 490)[0] / r['checks_month']
    need = 2 * (z * r['sd'] / lift_base) ** 2
    print(f"пилот: нужно {need:.0f} чеков в группе = {need / (r['checks_month'] / 2):.0f} мес; обрезка {2 * (z * r['sd_w'] / lift_base) ** 2:.0f}")
    for m in (1, 2, 3, 6):
        print(f"  MDE {m} мес: {z * r['sd_w'] * math.sqrt(2 / (m * r['checks_month'] / 2)):.0f} ₽")
    shown = r['checks_month'] / 2 * .7
    need2 = 2 * (z * r['hint_sd'] / lift_base) ** 2
    print(f"  σ выручки подсказок {r['hint_sd']:.1f}; нужно {need2:.0f} чеков = {need2 / (r['checks_month'] / 2):.1f} мес")
    for m in (1, 2, 3, 6):
        print(f"  MDE2 {m} мес: {z * r['hint_sd'] * math.sqrt(2 / (m * r['checks_month'] / 2)):.1f} ₽")
    print(f"  точность доли принятия ±{1.96 * math.sqrt(.05 * .95 / shown):.1%} при {shown:.0f} подсказках")


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    main()
