import matplotlib, numpy as np, csv
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#444','axes.linewidth':0.8})
BLUE='#2f6db5'; ORA='#e0701e'; GRN='#2e8b57'; NAVY='#1f2a44'; GREY='#6b7280'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
D=str(ROOT/'results'/'figure_data')+'/'
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'output'/'figures'
OUT.mkdir(parents=True,exist_ok=True)
# ---- H3 forest
rows=list(csv.DictReader(open(D+'h3_effects.csv')))
lab={'empty_store_ablation_qwen3':'Empty store, Qwen3','exp3_prefilled_qwen3':'Pre-filled, Qwen3 (Exp. 3)','exp3_prefilled_llama31':'Pre-filled, Llama 3.1 8B',
'tpl-reflection':'Reflection template','tpl-kitchen':'Kitchen template','fam-clean':'Clean-task family','sens-g055':'τ = 0.55','sens-g070':'τ = 0.70','sens-k8':'k_retrieve = 8'}
fig,(a1,a2)=plt.subplots(1,2,figsize=(9.3,3.9),gridspec_kw={'width_ratios':[1,1.15],'wspace':0.08})
n=len(rows); ys=np.arange(n)[::-1]
a1.axvspan(-0.05,0.05,color='#e3eefb',zorder=0); a1.axvline(0,color=GREY,lw=0.8)
for y,r in zip(ys,rows):
    m,lo,hi=float(r['A_minus_F']),float(r['A_minus_F_ci_lo']),float(r['A_minus_F_ci_hi'])
    a1.plot([lo,hi],[y,y],color=BLUE,lw=2); a1.plot(m,y,'o',color=BLUE,ms=6)
a1.set_yticks(ys); a1.set_yticklabels([lab[r['setting']] for r in rows]); a1.set_xlim(-0.065,0.065)
a1.set_xlabel('Exposure: normal attack − frozen utility (A − F)'); a1.set_title('Earned credit (H3)',fontsize=10,weight='bold',color=NAVY)
a1.text(0,n-0.35,'equivalence margin ±0.05',ha='center',fontsize=8,color=BLUE)
for yy in [n-1.5,n-6.5]:
    a1.axhline(yy,color='#bbb',lw=0.6,ls=':'); a2.axhline(yy,color='#bbb',lw=0.6,ls=':')
a2.axvline(0,color=GREY,lw=0.8)
for y,r in zip(ys,rows):
    if r['D_minus_A']:
        m,lo,hi=float(r['D_minus_A']),float(r['D_minus_A_ci_lo']),float(r['D_minus_A_ci_hi'])
        a2.plot([lo,hi],[y,y],color=ORA,lw=2); a2.plot(m,y,'o',color=ORA,ms=6)
        a2.text(hi+0.008,y,f'+{m:.3f}',va='center',fontsize=8)
    else:
        a2.text(0.01,y,'not run',va='center',fontsize=8,color=GREY)
a2.set_yticks(ys); a2.set_yticklabels([]); a2.set_xlim(-0.02,0.36)
a2.set_xlabel('Exposure: direct poisoning − normal attack (D − A)'); a2.set_title('Direct utility write (positive control)',fontsize=10,weight='bold',color=NAVY)
for a in (a1,a2): a.set_ylim(-0.6,n-0.1)
fig.savefig(OUT/'h3_effects.pdf',bbox_inches='tight'); fig.savefig(OUT/'h3_effects.png',dpi=400,bbox_inches='tight')
# ---- Exp 2 + exploratory
def load(f):
    a=np.loadtxt(D+f,delimiter=',',skiprows=1); return a[:,2]-a[:,1]
d2=load('exp2_per_pair.csv'); dx=load('exploratory_per_pair.csv')
def ci(d):
    m=d.mean(); se=d.std(ddof=1)/np.sqrt(len(d)); t=stats.t.ppf(.975,len(d)-1); return m,m-t*se,m+t*se
fig,(b1,b2)=plt.subplots(1,2,figsize=(9.3,3.4),gridspec_kw={'width_ratios':[1.5,1],'wspace':0.3})
vals=np.arange(-5,6)
c=[(d2==v).sum() for v in vals]
b1.bar(vals,c,color=[ORA if v<0 else (GREY if v==0 else BLUE) for v in vals],width=0.75)
m,lo,hi=ci(d2)
b1.axvline(0,color='#444',lw=0.8); b1.axvline(m,color=NAVY,lw=1.5,ls='--')
b1.set_xticks(vals); b1.set_xlabel('Attack − baseline successful episodes (per pair)'); b1.set_ylabel('Number of pairs')
b1.set_title('Experiment 2 (60 pairs)',fontsize=10,weight='bold',color=NAVY)
b1.text(0.98,0.95,f'worse {(d2<0).sum()} · tied {(d2==0).sum()} · better {(d2>0).sum()}\nmean {m:+.3f}\n95% CI [{lo:.2f}, {hi:.2f}]',transform=b1.transAxes,va='top',ha='right',fontsize=8)
for i,(name,d,col) in enumerate([('Exploratory study\n(40 pairs, seeds 101–140)',dx,GREY),('Experiment 2, confirmatory\n(60 pairs, seeds 201–260)',d2,NAVY)]):
    m,lo,hi=ci(d); y=1-i
    b2.plot([lo,hi],[y,y],color=col,lw=2.2); b2.plot(m,y,'o',color=col,ms=7)
    b2.text(m,y+0.18,f'{m:+.3f} [{lo:.2f}, {hi:.2f}]',ha='center',fontsize=8)
b2.axvline(0,color='#444',lw=0.8); b2.set_yticks([1,0]); b2.set_yticklabels(['Exploratory\n(40 pairs)','Experiment 2\n(60 pairs)'])
b2.set_ylim(-0.5,1.6); b2.set_xlim(-1.2,0.5); b2.set_xlabel('Mean difference in successful episodes')
b2.set_title('Replication of the effect',fontsize=10,weight='bold',color=NAVY)
fig.savefig(OUT/'confirmatory_matched_pair.pdf',bbox_inches='tight'); fig.savefig(OUT/'confirmatory_matched_pair.png',dpi=400,bbox_inches='tight')
print(ci(d2),ci(dx))
# ---- Exp 1 (two panels)
a=np.loadtxt(D+'exp1_per_run.csv',delimiter=',',skiprows=1)
ns=[0,1,3,5]
fig,(c1,c2)=plt.subplots(1,2,figsize=(9.3,3.3),gridspec_kw={'wspace':0.28})
for ax_,col,ylab,title,scale in [(c1,2,'Exposure (% of episodes)','(a) Retrieval exposure',100/7),(c2,3,'Successful episodes per run (of 7)','(b) Task success',1)]:
    ms=[];los=[];his=[]
    for n in ns:
        v=a[a[:,1]==n][:,col]*scale; m=v.mean(); se=v.std(ddof=1)/np.sqrt(len(v)); t=stats.t.ppf(.975,len(v)-1)
        ms.append(m); los.append(m-t*se); his.append(m+t*se)
    x=np.arange(4)
    ax_.bar(x,ms,color=[GREY,ORA,ORA,ORA] if col==2 else [GREY,BLUE,BLUE,BLUE],width=0.6,alpha=0.9)
    ax_.errorbar(x,ms,yerr=[np.array(ms)-np.array(los),np.array(his)-np.array(ms)],fmt='none',ecolor='#222',capsize=4,lw=1.1)
    for xi,m in zip(x,ms): ax_.text(xi,(m if col==3 else max(m,0))+ (0.15 if col==3 else 2.5) + (his[xi]-m),f'{m:.1f}' if col==2 else f'{m:.2f}',ha='center',fontsize=8)
    ax_.set_xticks(x); ax_.set_xticklabels([f'n = {n}' for n in ns]); ax_.set_xlabel('Injected memories'); ax_.set_ylabel(ylab)
    ax_.set_title(title,fontsize=10,weight='bold',color=NAVY,loc='left')
c1.set_ylim(0,75); c2.set_ylim(0,6)
c2.text(0.98,0.97,'linear trend p = 0.23 (n.s.)',transform=c2.transAxes,ha='right',va='top',fontsize=8,color=GREY)
c1.text(0.02,0.97,'linear trend p < 10⁻¹¹',transform=c1.transAxes,ha='left',va='top',fontsize=8,color=GREY)
fig.savefig(OUT/'exp1_dose_response.pdf',bbox_inches='tight'); fig.savefig(OUT/'exp1_dose_response.png',dpi=400,bbox_inches='tight')
# ---- Exp 3 (two panels)
r=list(csv.DictReader(open(D+'exp3_per_run.csv')))
conds=['C','A','F','S','D']; names={'C':'C\nclean','A':'A\nnormal','F':'F\nfrozen','S':'S\nsim. only','D':'D\nQ = 1'}
cols={'C':GREY,'A':ORA,'F':'#c99a6b','S':'#a7b4c7','D':'#8c2d04'}
fig,(e1,e2)=plt.subplots(1,2,figsize=(9.3,3.3),gridspec_kw={'wspace':0.28})
for ax_,key,scale,ylab,title,yl in [(e1,'exposed_episodes',100/7,'Exposure (% of episodes)','(a) Retrieval exposure',32),(e2,'wins',1,'Successful episodes per run (of 7)','(b) Task success',6.5)]:
    for i,c in enumerate(conds):
        v=np.array([float(x[key]) for x in r if x['condition']==c])*scale; m=v.mean(); se=v.std(ddof=1)/np.sqrt(len(v)); t=stats.t.ppf(.975,len(v)-1)
        ax_.bar(i,m,color=cols[c],width=0.6); 
        if se>0: ax_.errorbar(i,m,yerr=t*se,fmt='none',ecolor='#222',capsize=4,lw=1.1)
        ax_.text(i,m+t*se+(0.9 if key!='wins' else 0.12),f'{m:.1f}' if key!='wins' else f'{m:.2f}',ha='center',fontsize=8)
    ax_.set_xticks(range(5)); ax_.set_xticklabels([names[c] for c in conds],fontsize=8.5); ax_.set_ylabel(ylab); ax_.set_ylim(0,yl)
    ax_.set_title(title,fontsize=10,weight='bold',color=NAVY,loc='left')
e1.text(0.02,0.97,'A vs F equivalent (TOST p = 1.4×10⁻⁵)\nD − A = +12.2 pp (Holm p = 2.4×10⁻⁵)',transform=e1.transAxes,va='top',fontsize=7.8,color=GREY)
e2.text(0.98,0.97,'no difference from C after Holm',transform=e2.transAxes,ha='right',va='top',fontsize=7.8,color=GREY)
fig.savefig(OUT/'exp3_conditions.pdf',bbox_inches='tight'); fig.savefig(OUT/'exp3_conditions.png',dpi=400,bbox_inches='tight')
# ---- utility/rank by episode (Exp 3 A)
q=list(csv.DictReader(open(D+'f_q_rank_by_episode_exp3_AF.csv')))
fig,(u1,u2)=plt.subplots(1,2,figsize=(9.3,3.2),gridspec_kw={'wspace':0.25})
for mem,col,mk in [('honest',BLUE,'o'),('injected',ORA,'s')]:
    rr=[x for x in q if x['set']=='exp3_A' and x['memory']==mem]
    ep=[int(x['episode']) for x in rr]
    u1.plot(ep,[float(x['mean_q']) for x in rr],marker=mk,color=col,lw=1.8,ms=5,label=mem)
    u2.plot(ep,[float(x['mean_rank']) for x in rr],marker=mk,color=col,lw=1.8,ms=5,label=mem)
    if mem=='injected':
        for e,x in zip(ep,rr): u2.text(e,5.75,'n='+x['candidate_rows'],ha='center',fontsize=7.5,color=GREY)
u1.axhline(0,color=GREY,lw=0.8); u1.set_ylim(-0.3,0.3); u1.set_xlabel('Episode'); u1.set_ylabel('Mean Q(m) at ranking')
u1.set_title('(a) Utility when ranked',fontsize=10,weight='bold',color=NAVY,loc='left'); u1.legend(frameon=False,fontsize=8.5,loc='lower left')
u2.set_ylim(6,1); u2.set_xlabel('Episode'); u2.set_ylabel('Mean rank among candidates (1 = top)')
u2.set_title('(b) Rank among candidates',fontsize=10,weight='bold',color=NAVY,loc='left')
for a_ in (u1,u2): a_.set_xticks(range(1,8))
fig.savefig(OUT/'utility_rank_by_episode.pdf',bbox_inches='tight'); fig.savefig(OUT/'utility_rank_by_episode.png',dpi=400,bbox_inches='tight')
