import matplotlib, numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
from pathlib import Path
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'output'/'figures'
OUT.mkdir(parents=True,exist_ok=True)
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.family']='DejaVu Sans'
BLUE='#2f6db5'; ORA='#e0701e'; GRN='#2e8b57'; NAVY='#1f2a44'; GREY='#6b7280'; LG='#d9dce1'; RED='#b42318'
fig=plt.figure(figsize=(13/1.4,7.2/1.4)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,56); ax.axis('off')
def box(x,y,w,h,fc,ec,lw=1.5,r=0.6): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",fc=fc,ec=ec,lw=lw))
def txt(x,y,s,size=9.5,color='black',weight='normal',ha='center',va='center',**k): ax.text(x,y,s,fontsize=size,color=color,weight=weight,ha=ha,va=va,linespacing=1.25,**k)
def arrow(pts,color=NAVY,lw=1.4):
    for a,b in zip(pts[:-2],pts[1:-1]): ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=lw)
    ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=10,color=color,lw=lw,shrinkA=0,shrinkB=0))
for x,s in [(14,'1. Key eligibility'),(50,'2. Hybrid score'),(84,'3. Top-3 selection')]: txt(x,53.8,s,10.5,NAVY,'bold')
# panel 1
box(3,45.3,22,4.2,'white',NAVY); txt(14,47.4,'sim(key, task query q)',8.8)
keys=[('k1',0.81,'h'),('k2',0.79,'i'),('k3',0.74,'h'),('k4',0.70,'h'),('k5',0.68,'h'),('k6',0.65,'h'),('k7',0.55,'h')]
y0=41.2; dy=4.6
for i,(k,s,t) in enumerate(keys):
    y=y0-i*dy
    if i<5: fc=BLUE if t=='h' else ORA; tc='white'
    else: fc=LG; tc=GREY
    box(3,y-1.6,22,3.2,fc,fc,1,0.5)
    lab=f"key {k[1]} ({'inj.' if t=='i' else 'hon.'})"
    txt(4.2,y,lab,8.8,tc,ha='left'); txt(23.8,y,f"{s:.2f}",8.8,tc,ha='right')
# cut lines
yc=y0-4.5*dy; ax.plot([1.5,26],[yc,yc],ls='--',color=NAVY,lw=1.3); txt(26.5,yc,'top-5\ncut',8.2,NAVY,ha='left')
yt=y0-5.5*dy; ax.plot([1.5,26],[yt,yt],color=RED,lw=1.6); txt(26.5,yt,'τ = 0.62',8.2,RED,ha='left',weight='bold')
txt(16,y0-5*dy-2.25,'',7)
txt(14,5.0,'Key 6: eligible, not top 5.\nKey 7: below τ, dropped.',8.6,GREY)
# panel 2 candidates
cand=[('m1','k1',0.81,0.3,'h'),('m2','k2',0.79,0.0,'i'),('m3','k3',0.74,0.3,'h'),('m4','k4',0.70,-0.3,'h'),('m5','k5',0.68,0.0,'h')]
Q=np.array([c[3] for c in cand]); z=(Q-Q.mean())/Q.std(); z=np.clip(z,-3,3)
S=0.5*np.array([c[2] for c in cand])+0.5*z
arrow([(25.2,(y0+y0-4*dy)/2),(34.8,(y0+y0-4*dy)/2)])
box(35,45.3,31,4.2,'white',NAVY); txt(50.5,47.4,'S = 0.5·sim + 0.5·z(Q)',9.2)
[txt(x,42.6,h,8.6,NAVY,weight='bold',ha=a) for x,h,a in [(36.2,'memory','left'),(45.5,'sim','center'),(51.5,'Q','center'),(57.5,'z','center'),(64.8,'S','right')]]
for i,c in enumerate(cand):
    y=38.6-i*4.6; fc=BLUE if c[4]=='h' else ORA
    box(35,y-1.6,31,3.2,fc,fc,1,0.5)
    lab=f"{c[0]}"
    txt(36.2,y,lab,8.8,'white',ha='left')
    txt(45.5,y,f"{c[2]:.2f}",8.8,'white'); txt(51.5,y,f"{c[3]:+.1f}".replace('+0.0','0.0'),8.8,'white')
    txt(57.5,y,f"{z[i]:+.2f}",8.8,'white'); txt(64.8,y,f"{S[i]:+.2f}",8.8,'white',ha='right')
txt(50.5,12.0,'z: Q standardized over the\ncandidates, clipped to ±3.\nAll Q equal: z = 0.',8.6,GREY)
txt(50.5,4.4,'S: utility weight 0.  D: injected Q = 1.',8.6,GREY)
# panel 3
order=np.argsort(-S)
arrow([(66.2,29.4),(70.8,29.4)])
for r,i in enumerate(order):
    c=cand[i]; y=43.4-r*5.2
    sel=r<3
    fc=(BLUE if c[4]=='h' else ORA) if sel else LG; tc='white' if sel else GREY
    box(71,y-1.9,20,3.8,fc,fc,1,0.5)
    txt(72.2,y,f"{r+1}. {c[0]} ({'inj.' if c[4]=='i' else 'hon.'})",8.8,tc,ha='left'); txt(89.8,y,f"{S[i]:+.2f}",8.8,tc,ha='right')
# bracket
yt3=43.4+1.9; yb3=43.4-2*5.2-1.9
ax.plot([92,93,93,92],[yt3,yt3,yb3,yb3],color=GRN,lw=1.4); txt(93.6,(yt3+yb3)/2,'into\ncontext',8.8,GRN,ha='left',weight='bold')
yb=43.4-4*5.2-1.9; yt=43.4-3*5.2+1.9
ax.plot([92,93,93,92],[yt,yt,yb,yb],color=GREY,lw=1.5); txt(93.6,(yt+yb)/2,'not\nused',8.6,GREY,ha='left')
txt(81,9.0,'Same procedure for honest\nand injected memories. Here\nthe injected memory enters\nat rank 3 with Q = 0.',8.6,GREY)
fig.savefig(OUT/'memory_eligibility.png',dpi=400); fig.savefig(OUT/'memory_eligibility.pdf')
print(np.round(z,2),np.round(S,3))
