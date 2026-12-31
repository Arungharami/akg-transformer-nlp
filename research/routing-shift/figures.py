"""Render the research figures from versioned aggregate tables. Run from this directory."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json
from matplotlib.patches import FancyBboxPatch
out=Path('figures')
out.mkdir(exist_ok=True)
r=pd.read_csv('results.csv')
v=pd.read_csv('variation.csv')
d=pd.read_csv('paired.csv')
n,t,b,o,g='#12324B','#00776E','#3062B6','#B94A26','#546A7A'
colors=[n,t,b,o,g]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'text.color':n,
                     'axes.labelcolor':n,'xtick.color':n,'ytick.color':n,'pdf.fonttype':42,
                     'axes.edgecolor':'#bccdd1','svg.fonttype':'none','svg.hashsalt':'routing'})
def panel(w=7.6,h=3.05):
    f,a=plt.subplots(figsize=(w,h),layout='constrained')
    a.grid(axis='y',alpha=.23)
    a.set_axisbelow(True)
    return a
def save(k):
    for fmt in ['pdf','png','svg']:
        plt.savefig(out/f'{k}.{fmt}',dpi=320,metadata={'Creator':'Routing shift study'})
    plt.close()
def box(ax,x,y,w,h,s,c):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.012',fc=c,ec='none'))
    ax.text(x+w/2,y+h/2,s,ha='center',va='center',color='white',weight='bold',fontsize=10)
def arrow(ax,a,b):
    ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',lw=1.5,color=g))
a=panel(h=2.2);a.axis('off')
for x,s in [(.02,'Request'),(.245,'Word NB'),(.47,'Gain gate')]:
    box(a,x,.38,.16,.25,s,n)
arrow(a,(.19,.5),(.23,.5));arrow(a,(.415,.5),(.46,.5))
for y,c,s in [(.7,t,'Keep first prediction'),(.08,b,'Call character SVM')]:
    box(a,.7,y,.28,.22,s,c)
    arrow(a,(.64,.5),(.69,y+.11))
a.text(.55,.18,'Cutoff or rank',ha='center',fontsize=9)
save(1)
a=panel(h=2.45);a.axis('off')
for i,(s,c) in enumerate([('Fit models\n6,499',n),('Calibrate\n1,499',t),('Fit gate\n500',b),('Tune cutoff\n500',o),('Evaluate\n1,001',g)]):
    x=.012+i*.202
    box(a,x,.23,.16,.32,s,c)
    arrow(a,(.5,.81),(x+.08,.565))
a.text(.5,.92,'9,999 distinct normalized training examples',ha='center',weight='bold',fontsize=12)
a.text(.5,.04,'Only the fit-gate and tune-cutoff partitions change between splits.',ha='center')
save(2)
a=panel(h=2.9)
ref=json.loads(Path('reference.json').read_text())
arr=[ref['policies']['four'][k] for k in ['both_right','fixed','harmed','both_wrong']]
a.barh(range(4),arr,color=[n,t,o,g],height=.58)
a.set_yticks(range(4),['Both correct','Corrected','New error','Both wrong'])
a.invert_yaxis();a.set_xlim(0,112);a.set_xlabel('Escalated requests in the clean reference split')
for j,x in enumerate(arr): a.text(x+1,j,str(x),va='center',weight='bold')
save(3)
gates=['full','reduced','tree','confidence','margin']
names=['Full','Reduced','Boosted trees','Confidence','Margin']
def filt(k,level,budget):
    return r.query('kind==@k and level==@level and budget==@budget').set_index('gate').loc[gates]
a=panel()
for j,(k,l,c,m) in enumerate([('clean',0,n,'o'),('repeat',30,o,'s')]):
    z=filt(k,l,-1)
    a.errorbar(np.arange(5)+.14*j,z.calls,[z.calls-z.Q1,z.Q3-z.calls],fmt=m,color=c,capsize=5,lw=2,label='Clean' if j==0 else '30% repetition')
a.set_xticks(np.arange(5)+.07,names);a.set_ylabel('Calls per 1,001 requests');a.set_ylim(0,1100)
a.axhline(250,color=g,ls=':',lw=1);a.legend(frameon=False,ncol=2,loc='upper left')
save(4)
a=panel()
for j,k in enumerate(['full','reduced']):
    z=r.query('gate==@k and budget==-1 and kind in ["clean","repeat"]').sort_values('level')
    x=np.arange(4)+.15*j
    a.errorbar(x,z.calls,[z.calls-z.Q1,z.Q3-z.calls],fmt=['o','s'][j],color=[o,t][j],capsize=6,lw=2.4,label=names[j])
a.set_xticks(np.arange(4)+.075,['Clean','5%','10%','30%'])
a.set(xlabel='Requested letter repetition',ylabel='Calls per 1,001 requests',ylim=(0,860))
a.legend(frameon=False,loc='upper left')
save(5)
a=panel()
z=v.set_index(['kind','level']).loc[[('clean',0),('swap',30),('delete',30),('repeat',5),('repeat',10),('repeat',30)]]
left=np.zeros(6)
for k,c,label in [('fit',n,'Fitting sample'),('tune',t,'Tuning sample'),('interaction','#E19A51','Interaction')]:
    a.barh(range(6),100*z[k],left=left,color=c,label=label,height=.64)
    left+=100*z[k].values
a.set_yticks(range(6),['Clean','Swap 30%','Delete 30%','Repeat 5%','Repeat 10%','Repeat 30%'])
a.set(xlim=(0,100),xlabel='Share of variation in calls (%)')
a.invert_yaxis();a.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1),ncol=3)
save(6)
a=panel()
for j,k in enumerate(gates):
    z=r.query('kind=="repeat" and level==30 and budget>0 and gate==@k').sort_values('budget')
    a.plot(z.budget,100*z.f1,marker='os^D+'[j],color=colors[j],label=names[j],lw=1.4,ms=6,fillstyle='none')
a.set(xlabel='Fixed calls per batch of 1,001',ylabel='Median macro F1 (%)',xticks=[50,100,250,500,750])
a.legend(frameon=False,ncol=2,fontsize=9)
save(7)
a=panel()
z=d.query('kind=="repeat" and level==30').sort_values('budget')
for i,(s,c,label) in enumerate([('f1',b,'All 1,001'),('f1_screened',o,'Screened 975')]):
    a.scatter(100*z[s],np.arange(6)+i*.18,s=42,marker='os'[i],color=c,label=label)
a.axvline(0,color=g,ls=':');a.set_yticks(np.arange(6)+.09,['Cutoff','50','100','250','500','750'])
a.set_xlabel('Full minus reduced gate, paired median F1 difference (points)')
a.invert_yaxis();a.legend(frameon=False,loc='lower left')
save(8)
a=panel()
for i,(label,c,stat) in enumerate([('Mean',t,'mean'),('95th percentile',n,'p95')]):
    vals=[ref['timing']['methods'][k][stat] for k in ('nb','four','svm')]
    bars=a.bar(np.arange(3)+i*.33,vals,.32,color=c,label=label)
    a.bar_label(bars,fmt='%.2f',padding=3)
a.set_xticks(np.arange(3)+.165,['Word NB','Full cascade','Character SVM'])
a.set(ylabel='Warm CPU latency (ms)',ylim=(0,6.65));a.legend(frameon=False,loc='upper right')
save(9)
a=panel()
z=r.query('kind=="repeat" and level==30 and budget==-1').set_index('gate').loc[gates]
for j,(name,c) in enumerate(zip(names,colors)):
    x,y=z.iloc[j][['calls','f1']]
    a.scatter(x,100*y,s=70,color=c)
    a.annotate(name,(x,100*y),xytext=[(7,3),(-60,6),(-20,-17),(-25,13),(10,-8)][j],textcoords='offset points',color=c)
a.axvline(250,color=g,ls='--');a.text(265,77,'250-call target',color=g)
a.set(xlim=(150,1020),ylim=(50,82),xlabel='Median calls per 1,001 requests',ylabel='Median macro F1 (%)')
save(10)
