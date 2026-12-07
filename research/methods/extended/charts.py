from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).parent
out = root / 'charts'
out.mkdir(exist_ok=True)
def load(name):
    with (root/'results'/f'{name}.csv').open(encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))

monthly = load('monthly_metrics')
summary = load('summary')
intervals = load('paired_intervals')
labels = {'popular':'Популярность','rules_pop':'Правила + популярность','hybrid':'Гибрид №4',
          'clean_hybrid':'Гибрид с фильтром','rank_tuned':'Совместное ранжирование','similarity':'Сходство',
          'clean_rules_pop':'Правила + популярность с фильтром','rank_plain':'Без бонусов','rank_price':'Бонус цены',
          'rank_family':'Разные группы','multi_hybrid':'Только многотоварные'}
colors = ['#7C869B','#B75C35','#214F9B','#008173','#BB3E7A','#855BB4']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':11,
                     'axes.labelcolor':'#1C3D42','text.color':'#1C3D42'})

def canvas():
    return plt.subplots(figsize=(11,4.7),layout='constrained')
def finish(fig, filename, title):
    fig.suptitle(title, fontweight='bold', fontsize=17)
    fig.savefig(out/f'{filename}.png',dpi=145)
    plt.close(fig)
def monthplot(key, title, filename, methods):
    fig,ax=canvas()
    for color, method in zip(colors,methods):
        rows=[r for r in monthly if r['method']==method]
        ax.plot(range(6,11),[float(r[key])*100 for r in rows],marker='o',label=labels[method],color=color,lw=2)
    ax.set_xticks(range(6,11),['Июнь','Июль','Август','Сентябрь','Октябрь'])
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.set_ylim(bottom=0); ax.grid(axis='y',alpha=.25);ax.legend(ncol=2,frameon=False)
    finish(fig,filename,title)

methods=['popular','rules_pop','hybrid','clean_hybrid','rank_tuned']
monthplot('hit3','Точность на следующем месяце','01-monthly',methods)
monthplot('head_share','Доля мест, занятая четырьмя лидерами выдачи','02-concentration',methods)
fig,ax=canvas()
for color,method in zip(colors,methods+['similarity']):
    row=next(r for r in summary if r['method']==method)
    ax.scatter(float(row['macro_head_share'])*100,float(row['macro_hit3'])*100,s=95,label=labels[method],color=color)
ax.set_xlabel('Доля четырёх лидеров выдачи, %');ax.set_ylabel('Средний месячный Hit@3, %')
ax.grid(alpha=.22);ax.legend(loc='lower left',ncol=2,frameon=False)
finish(fig,'03-tradeoff','Точность и концентрация по пяти месяцам')
fig, ax = canvas()
rows=[r for r in intervals if r['month']=='10']
lab=['Вклад категорий','Фильтр цены при обучении','Только многотоварные чеки','Совместное ранжирование','Бонус цены','Штраф за повтор группы']
for i,r in enumerate(rows):
    x,lo,hi=[float(r[k])*100 for k in ('delta','low','high')]
    ax.plot([lo,hi],[i,i],color='#148373',lw=3)
    ax.scatter(x,i,color='#1C3D42',zorder=3)
ax.axvline(0,color='#899AA2',ls='--');ax.set_yticks(range(len(rows)),lab);ax.invert_yaxis()
ax.set_xlabel('Изменение Hit@3, п. п.');ax.grid(axis='x',alpha=.24)
finish(fig,'04-ablation','Что даёт каждый компонент · октябрь, 386 чеков')
fig,ax=canvas()
methods=['hybrid','clean_hybrid','rank_plain','rank_price','rank_family','rank_tuned']
rows=[next(r for r in monthly if r['month']=='10' and r['method']==m) for m in methods]
for i,r in enumerate(rows):
    y=float(r['family_diversity'])*100; x=float(r['hit3'])*100
    ax.scatter(x,y,s=85,color=colors[i],label=labels[methods[i]])
ax.set_xlabel('Hit@3, %');ax.set_ylabel('Пары из разных товарных групп, %')
ax.grid(alpha=.24);ax.legend(loc='lower right',ncol=2,frameon=False)
finish(fig,'05-diversity','Точность и разнообразие · октябрь')
