from pathlib import Path
import csv,os
os.chdir(Path(__file__).parent)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from matplotlib.ticker import PercentFormatter
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objects as go
from PIL import Image
def load(name):return list(csv.DictReader(open(name+'.csv',encoding='utf-8-sig')))
names=['Популярность','Правила','Сходство','Гибрид'];keys=['popularity','rules','item_similarity','hybrid'];colors=['#73869B','#DB693E','#5265C3','#008574']
M=load('metrics');S=load('segments');H=load('history');C=load('intervals');F=load('filters');E=load('errors')
def get(k=3,h=1):return [r for r in M if r['month']=='10' and int(r['hidden'])==h and int(r['k'])==k]
def vals(metric,k=3,h=1):return np.array([float(r[metric]) for r in get(k,h)])
out=Path('charts');out.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A7BCBF','text.color':'#163940','axes.labelcolor':'#163940','xtick.color':'#24484B','ytick.color':'#24484B','axes.titleweight':'bold','axes.titlepad':15})
def fig(height=4.25):
 return plt.subplots(figsize=(10,height),layout='constrained')
def finish(i,title):
 plt.gcf().suptitle(title,fontsize=16,fontweight='bold')
 plt.savefig(out/(i+'.png'),dpi=175);plt.close()
def per(v):return ('%.1f'%v).replace('.',',')+'%'
def bars(i,labels,arr,title):
 f,a=fig(4.55);xs=np.arange(len(labels))
 for j,vs in enumerate(arr):
  z=a.bar(xs+(j-1.5)*.225,vs*100,.21,color=colors[j],label=names[j]);a.bar_label(z,labels=[per(x*100) for x in vs],fontsize=9,padding=3)
 a.set_xticks(xs,labels);a.set_ylim(0,np.max(arr)*130);a.yaxis.set_major_formatter(PercentFormatter(100,0));a.legend(ncol=4,frameon=False,loc='upper center',fontsize=11);finish(i,title)
bars('01_quality',['Hit@1','Hit@3','Precision@3','F1@3'],np.array([vals('hit',1),vals('hit'),vals('precision'),vals('f1')]).T,'Как часто модель восстанавливает скрытый товар')
def lines(i,X,Y,title,xlabel):
 f,a=fig(4.35)
 for j,y in enumerate(Y):
  a.plot(X,100*np.array(y),color=colors[j],label=names[j],ls=['-','-','-.','--'][j],lw=[2,4,2,2][j],marker=['o','s','D','o'][j],ms=[6,9,6,5][j])
 a.set_xticks(X);a.set_xlabel(xlabel);a.set_ylim(0,np.max(Y)*135);a.yaxis.set_major_formatter(PercentFormatter(100,0));a.grid(axis='y',alpha=.22);a.legend(ncol=4,loc='upper center',frameon=False,fontsize=11);finish(i,title)
K=[1,3,5,10]
lines('02_k',K,np.array([vals('hit',k) for k in K]).T,'Доля попаданий в зависимости от длины списка','Число рекомендаций K')
lines('03_history',[300,1000,2000,2910],[[float(r['hit']) for r in H if r['method']==m] for m in keys],'Hit@3 при разной глубине истории','Последние чеки до октября, шт.')
f,a=fig(4.4);items=[r for r in C if r['k']=='3'];a.axvline(0,ls='--',color='#879796')
for i,r in enumerate(items):
 v,l,h=[float(r[k])*100 for k in ['delta','low','high']];a.plot([l,h],[i,i],lw=4,color='#078575' if l>0 else '#96ABBE');a.scatter(v,i,color='#15383D',s=55,zorder=5);a.text(6.65,i,('%+.2f'%v).replace('.',','),va='center')
a.set_yticks(range(6),[names[keys.index(r['method'])]+' − '+names[keys.index(r['base'])] for r in items]);a.invert_yaxis();a.set_xlim(-5,8.3);a.set_xlabel('Разница Hit@3, процентные пункты');finish('04_intervals','Парные 95%-е интервалы по 386 чекам')
def heat(i,A,labs,title):
 f,a=fig(.5*len(labs)+1.5);cm=LinearSegmentedColormap.from_list('map',['#EDF6F3','#007365']);arr=np.array(A)*100
 a.imshow(arr,cmap=cm,aspect='auto');a.set_xticks(range(4),names);a.set_yticks(range(len(labs)),labs)
 for (y,x),v in np.ndenumerate(arr):a.text(x,y,per(v),ha='center',va='center',color='white' if v>arr.min()+np.ptp(arr)*.6 else '#15383D',weight='bold')
 a.tick_params(length=0,pad=7);finish(i,title)
cats=[r for r in E if r['method']==keys[0] and int(r['n'])>=10]
heat('05_errors',[[float(next(r for r in E if r['method']==m and r['category']==c['category'])['miss_rate']) for m in keys] for c in cats],[c['category']+' · '+c['n'] for c in cats],'Доля промахов в топ-3 по категории цели')
heat('06_filters',np.array([float(r['hit']) for r in F]).reshape(4,5).T,['Все продажи','Только 2+ товара','Цена от 1 ₽','Цена от 1 ₽ и 2+ товара','До 10 товаров'],'Как отбор обучающих чеков меняет Hit@3')
rad=np.array([vals('hit',1),vals('hit'),vals('ndcg'),vals('coverage'),vals('full'),vals('diversity')]);rad/=rad.max(axis=1)[:,None]
f,axes=plt.subplots(1,4,figsize=(12,4.3),subplot_kw={'projection':'polar'},layout='constrained')
theta=np.linspace(0,2*np.pi,7)
for j,a in enumerate(axes):
 a.set_theta_offset(np.pi/2);a.set_theta_direction(-1);a.set_xticks(theta[:-1],['Hit@1','Hit@3','NDCG','Охват','Тройка','Разн.'],fontsize=10);a.set_ylim(0,1);a.set_yticks([.5,1],[]);a.plot(theta,np.r_[rad[:,j],rad[0,j]],color=colors[j],lw=2);a.fill(theta,np.r_[rad[:,j],rad[0,j]],color=colors[j],alpha=.2);a.set_title(names[j],fontsize=13,color=colors[j],pad=20)
finish('07_radar','Профиль методов относительно лидера по каждой оси')
groups=['2','3–4','5–9','10+'];Z=np.array([float(r['hit']) for r in S]).reshape(4,4,4).transpose(0,2,1)*100
heat('08_baskets',Z[:,:,1].T/100,[a+' поз. · '+str(n) for a,n in zip(groups,[123,103,87,73])],'Hit@3 по исходному размеру корзины')
f=plt.figure(figsize=(10,6));a=f.add_subplot(projection='3d');xx,yy=np.meshgrid(range(4),range(4));a.plot_surface(xx,yy,Z[3],cmap='viridis',alpha=.8);a.scatter(xx,yy,Z[3],color='#142F33');a.set_xticks(range(4),K);a.set_yticks(range(4),groups);a.set_xlabel('Длина списка K',labelpad=10);a.set_ylabel('Товаров в чеке',labelpad=12);a.set_zlabel('Hit@K, %');a.view_init(27,-55);a.set_zlim(0,Z.max());f.subplots_adjust(left=0,right=1,top=.95,bottom=.08);finish('09_surface','Гибрид · размер корзины и длина списка')
g=go.Figure()
for j in range(4):
 g.add_surface(z=Z[j],x=K,y=[0,1,2,3],colorscale='Viridis',cmin=0,cmax=Z.max(),visible=j==3,colorbar=dict(title='Hit, %',len=.55),customdata=np.repeat(np.array(groups)[:,None],4,axis=1).tolist(),hovertemplate='K = %{x}<br>Товаров: %{customdata}<br>Hit: %{z:.2f}%<extra></extra>')
g.update_layout(title='Размер корзины и Hit@K',margin=dict(l=5,r=5,b=5,t=115),scene=dict(xaxis=dict(title='K',tickvals=K),yaxis=dict(title='Товаров',tickvals=list(range(4)),ticktext=groups),zaxis=dict(title='Hit, %',range=[0,Z.max()+1])),updatemenus=[dict(active=3,x=0,y=1.09,xanchor='left',buttons=[dict(label=n,method='update',args=[dict(visible=[j==i for j in range(4)])]) for i,n in enumerate(names)])])
g.write_html(out/'interactive.html',include_plotlyjs=True,config={'displaylogo':False})
bars('10_two',['Hit@3','Precision@3','Recall@3','F1@3'],np.array([vals(m,3,2) for m in ['hit','precision','recall','f1']]).T,'Два скрытых товара · 263 чека')
