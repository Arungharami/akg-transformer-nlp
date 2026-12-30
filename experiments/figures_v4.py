"""Generate aggregate publication graphics, plus private diagnostics when rows are present."""
from pathlib import Path
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

navy,teal,blue,red,gold='#102c42','#007c73','#285fd6','#b93347','#ae6000'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':navy,'text.color':navy,'axes.edgecolor':'#aabbcc',
                     'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'taif'})

def render(root,dest):
    dest.mkdir(exist_ok=True,parents=True)
    study=json.loads((root/'study.json').read_text())
    data=study['conditions']
    matched=json.loads((root/'matched.json').read_text())
    clean=data['clean']
    levels=[0,5,10,15,20,25,30]
    def start(title,y):
        fig,ax=plt.subplots(figsize=(7.1,3.55),layout='constrained')
        ax.set_title(title,loc='left',pad=12,fontweight='bold',color=navy,fontsize=13)
        ax.set_ylabel(y)
        ax.grid(axis='y',alpha=.22)
        ax.set_axisbelow(True)
        return ax
    def save(k):
        for ext in ('pdf','svg','png'):
            plt.savefig(dest/(k+'.'+ext),dpi=320,metadata={'Creator':'TAIF'})
        plt.close()
    def lines(ax,series):
        for label,vals,color,m in series:
            ax.plot(levels,vals,color=color,label=label,lw=2,marker=m,ms=4)
        ax.set_xlabel('Requested severity (%)')
        ax.legend(frameon=False,fontsize=9,ncol=2)
    def rows(kind):
        return [clean]+[data[kind+str(i)] for i in levels[1:]]
    for k,title,unit,fn in [
        ('calls','A fixed threshold does not fix demand','Calls per 1,001',lambda r:r['policies']['four']['escalations']),
        ('quality','The same router reacts differently to each edit','Macro F1 (%)',lambda r:100*r['policies']['four']['macro_f1']),
        ('calibration','First-stage reliability under shift','ECE (%)',lambda r:100*r['calibration']['ece']),
        ('harm','New mistakes after escalation','Count per 1,001',lambda r:r['policies']['four']['harmed']),
        ('gain','Correction probabilities lose precision','Mean squared error',lambda r:r['correction_mse'])]:
        ax=start(title,unit)
        lines(ax,[(kind.title(),[fn(r) for r in rows(kind)],c,m) for kind,c,m in zip(
            ('delete','swap','repeat','case'),(red,blue,teal,navy),'os^D')])
        if k=='calls':
            ax.axhline(250,ls=':',color=gold)
        save(k)
    for k,kind in [('ablation','repeat'),('swap','swap')]:
        ax=start('Feature ablation under '+kind+' edits','Macro F1 (%)')
        lines(ax,[(label,[100*r['policies'][m]['macro_f1'] for r in rows(kind)],c,marker)
                  for label,m,c,marker in [('Full','four',red,'o'),('Uncertainty only','uncertainty_only',blue,'s'),
                                           ('Direct SVM','svm',teal,'^')]])
        save(k)
    ax=start('Repetition with a fixed allocation of 250 calls','Macro F1 (%)')
    lines(ax,[(m.title(),[100*matched[key]['250'][m]['macro_f1'] for key in ['clean']+['repeat'+str(i) for i in levels[1:]]],c,p)
              for m,c,p in [('four',teal,'s'),('confidence',blue,'o')]])
    save('matched')
    ax=start('Reliability of the first classifier','Observed accuracy')
    ax.plot([0,1],[0,1],ls=':',color=navy)
    for key,c in [('clean',teal),('swap30',blue)]:
        a=data[key]['reliability']
        ax.plot([z['confidence'] for z in a],[z['accuracy'] for z in a],marker='o',ms=4,color=c,label=key)
    ax.set_xlabel('Mean confidence in occupied bin')
    ax.legend(frameon=False)
    save('reliability')
    ax=start('Full coverage on clean requests','Macro F1 (%)')
    ms=['nb','random','confidence','ridge','four','margin','svm']
    bars=ax.bar(['NB','Random','Confidence','Ridge','Four','Margin','SVM'],[100*clean['policies'][m]['macro_f1'] for m in ms],
                color=[navy]*4+[blue,navy,teal])
    ax.bar_label(bars,fmt='%.2f')
    ax.set_ylim(0,100)
    save('models')
    ax=start('Four outcomes minus comparator, clean inputs','')
    for i,(m,v) in enumerate(clean['comparisons'].items()):
        ax.plot(np.array(v['ci95'])*100,[i,i],color=blue,lw=3)
        ax.scatter(v['estimate']*100,i,s=65,color=navy,zorder=3)
    ax.set_yticks(range(3),['Confidence','Ridge','Direct SVM'])
    ax.set_ylim(-.6,2.6)
    ax.set_xlabel('Macro F1 difference (points), paired 95% intervals')
    ax.axvline(0,ls=':',color=red)
    save('uncertainty')
    t=clean['timing']['methods']
    keys=['nb','four','svm']
    for stat in ['mean','p95']:
        ax=start('Warm CPU requests · batch size one',stat+' latency (ms)')
        for i,key in enumerate(('clean','swap30')):
            bars=ax.bar(np.arange(3)+i*.35,[data[key]['timing']['methods'][m][stat] for m in keys],width=.34,
                        color=[navy,teal][i],label=key)
            ax.bar_label(bars,fmt='%.2f')
        ax.set_xticks(np.arange(3)+.175,['NB','Four outcomes','Direct SVM'])
        ax.set_ylim(0,ax.get_ylim()[1]*1.18)
        ax.legend(frameon=False)
        save(stat)
    ax=start('Clean CPU operating points','Macro F1 (%)')
    for m,c in zip(keys,[navy,blue,teal]):
        x,y=t[m]['mean'],clean['policies'][m]['macro_f1']*100
        ax.scatter(x,y,s=95,color=c)
        ax.annotate(m.upper(),(x,y),xytext=(10,0),textcoords='offset points')
    ax.set(xlim=(.5,3.15),ylim=(79,90),xlabel='Mean latency (ms)')
    save('pareto')
    ax=start('No positive break-even rate on this CPU','Mean time (ms)')
    ax.plot([0,100],[t['nb']['mean']+clean['timing']['gate_ms']+r*t['svm']['mean'] for r in [0,1]],color=blue,lw=2,label='Constant-cost estimate')
    ax.axhline(t['svm']['mean'],color=teal,lw=2,label='Direct SVM')
    ax.scatter(100*clean['policies']['four']['escalations']/1001,t['four']['mean'],color=red,s=60,label='Measured cascade',zorder=4)
    ax.set_xlabel('Escalation rate (%)')
    ax.set_ylim(0,4)
    ax.legend(frameon=False)
    save('breakeven')
    for k,steps in [('architecture',['Request','Word NB','Calibrate','Net gain','Keep or call SVM']),
                    ('workflow',['Deduplicate','Fit models','Calibrate','Fit & tune','Internal pilot'])]:
        ax=start('Sequential policy' if k=='architecture' else 'Isolated evaluation stages','')
        ax.axis('off')
        for j,s in enumerate(steps):
            ax.text(.05+j*.214,.52,s,transform=ax.transAxes,ha='center',fontsize=9,color='white',
                    bbox=dict(facecolor=teal if j==3 else navy,edgecolor='none',boxstyle='round,pad=.6'))
            if j<4:
                ax.annotate('',xy=(.205+j*.214,.52),xytext=(.12+j*.214,.52),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',color=teal))
        ax.figure.set_size_inches(7.4,1.6)
        save(k)
    diag=json.loads((root/'diagnostics.json').read_text())
    ax=start('One model pair, five different router partitions','Calls per 1,001')
    for k,c,m in [('clean',teal,'o'),('repeat',red,'s')]:
        ax.scatter(range(5),[r['calls'] for r in diag[k]],color=c,marker=m,s=65,label=k)
    ax.set_xticks(range(5),[str(r['split_seed']) for r in diag['clean']])
    ax.set_xlabel('Router split seed')
    ax.legend(frameon=False)
    save('sensitivity')
    if (root/'clean.npz').exists():
        z=np.load(root/'clean.npz')
        ax=start('Four-outcome policy · clean requests','True class index')
        cm=confusion_matrix(z['truth'],np.where(z['four'],z['second'],z['first']))
        im=ax.imshow(cm,cmap='Blues',interpolation='nearest')
        ax.set_xlabel('Predicted class index')
        ax.grid(False)
        plt.colorbar(im,ax=ax,label='Requests')
        save('confusion')
        ax=start('Class support on the internal split','Requests')
        ax.bar(range(77),np.bincount(z['truth']),color=teal)
        ax.set_xlabel('Alphabetical class index')
        save('distribution')


if __name__=='__main__':
    render(Path(sys.argv[1]),Path(sys.argv[2]))
