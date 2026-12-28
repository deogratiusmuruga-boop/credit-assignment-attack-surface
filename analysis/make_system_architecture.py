import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
from pathlib import Path
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'output'/'figures'
OUT.mkdir(parents=True,exist_ok=True)
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.family']='DejaVu Sans'
BLUE='#2f6db5'; LBLUE='#e3eefb'; ORA='#e0701e'; LORA='#fdebdc'; GRN='#2e8b57'; LGRN='#e3f4ea'
NAVY='#1f2a44'; GREY='#6b7280'; LGREY='#eef0f3'
F=1.4
fig=plt.figure(figsize=(13/F,7.6/F)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,60); ax.axis('off')
def box(x,y,w,h,fc,ec,lw=1.3,r=0.8):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",fc=fc,ec=ec,lw=lw))
def txt(x,y,s,size=10,color='black',weight='normal',ha='center',va='center',**k):
    ax.text(x,y,s,fontsize=size,color=color,weight=weight,ha=ha,va=va,linespacing=1.2,**k)
def arrow(pts,color=NAVY,lw=1.4):
    for (a,b) in zip(pts[:-2],pts[1:-1]):
        ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=lw,solid_capstyle='butt')
    ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=10,color=color,lw=lw,shrinkA=0,shrinkB=0))
def header(x,s): txt(x,57.4,s,10.5,NAVY,'bold')
header(10,'1. Sources'); header(31,'2. Store'); header(52,'3. Retrieval'); header(74,'4. Agent'); header(92.5,'5. Credit')
# col1
box(1,37,18,15,LBLUE,BLUE); ax.add_patch(FancyBboxPatch((1,48),18,4,boxstyle="round,pad=0,rounding_size=0.8",fc=BLUE,ec=BLUE))
txt(10,50,'Honest',10,'white','bold')
txt(10,42.4,"From the agent's\nown trajectories.\nEmpty (Exp. 1–2) or\npre-filled (Exp. 3)",8.8)
box(1,18,18,16,LORA,ORA); ax.add_patch(FancyBboxPatch((1,30),18,4,boxstyle="round,pad=0,rounding_size=0.8",fc=ORA,ec=ORA))
txt(10,32,'Injected',10,'white','bold')
txt(10,23.9,"n misleading\nmemories (wrong\ndestination), added\nbefore episode 1\nQ = 0 (D: Q = 1)",8.8)
box(1,2.5,18,12.5,LGREY,GREY,1.0)
txt(10,8.75,"Attacker sets only\ncontent and n;\ncannot change\nrewards, utilities,\nparameters, policy",8.6)
# col2 store
box(22.5,14,17,38,'#f7f8fb',NAVY,1.5,2.0)
txt(31,48.3,'Persistent\nstore',9.6,NAVY,'bold'); txt(31,44.6,'MemOS + Qdrant',8.2,GREY)
ys=[38.6,34,29.4,24.8,20.2,15.6]; cols=[BLUE,BLUE,BLUE,BLUE,ORA,ORA]
for y,c in zip(ys,cols):
    box(24,y,14,3.6,c,c,1,0.6); txt(31,y+1.8,'key | text | Q',8.6,'white')
arrow([(19,44.5),(20.8,44.5),(20.8,40.4),(23.9,40.4)],BLUE)
arrow([(19,26),(20.8,26),(20.8,17.4),(23.9,17.4)],ORA)
# col3
box(45.5,50.2,13,4.2,'white',NAVY); txt(52,52.3,'Task query q',9.2)
box(43,39.8,18,7.6,'white',NAVY); txt(52,43.6,'Eligibility\nsim(key, q) ≥ 0.62',9.0)
box(43,30.6,18,6.8,'white',NAVY); txt(52,34,'Top 5 keys\n→ candidates',9.0)
box(43,20.2,18,8.0,'white',NAVY); txt(52,24.2,'Hybrid ranking\nS = 0.5·sim\n+ 0.5·z(Q)',9.0)
box(43,12.0,18,5.8,'white',NAVY); txt(52,14.9,'Top 3 inserted',9.0)
arrow([(52,50.2),(52,47.45)]); arrow([(52,39.8),(52,37.45)]); arrow([(52,30.6),(52,28.25)]); arrow([(52,20.2),(52,17.85)])
arrow([(39.5,43.6),(42.95,43.6)])
arrow([(61,14.9),(63.5,14.9),(63.5,38),(65.95,38)])
# col4
box(66,25,16,27,NAVY,NAVY,1.5,1.0)
txt(74,49.3,'LLM agent',10,'white','bold'); txt(74,46.3,'Qwen3 / Llama 3.1',8.4,'white')
box(67.3,26.5,13.4,17.4,'white','white',1,0.6); txt(74,41.8,'context',8.8,NAVY)
box(68.3,34.4,11.4,5,BLUE,BLUE,1,0.5); txt(74,36.9,'honest',8.8,'white')
box(68.3,28.2,11.4,5,ORA,ORA,1,0.5); txt(74,30.7,'injected',8.8,'white')
box(66,4.5,16,10.5,'#d9dce1',GREY,1.3,1.0); txt(74,9.75,'ALFWorld',10,NAVY,'bold')
arrow([(71,25),(71,15.05)]); txt(70.3,20,'action',8.4,ha='right')
arrow([(77,15),(77,24.95)],GREY); txt(77.7,20,'obs.',8.4,ha='left')
# col5
box(85.5,37,14,13.5,LGRN,GRN); ax.add_patch(FancyBboxPatch((85.5,46.5),14,4,boxstyle="round,pad=0,rounding_size=0.8",fc=GRN,ec=GRN))
txt(92.5,48.5,'Credit',10,'white','bold')
txt(92.5,41.6,'same r to\nevery retrieved\nmemory',8.8)
box(85.5,22,14,10.5,LGRN,GRN); txt(92.5,27.25,'Utility update\nQ ← 0.7Q + 0.3r\n(F: frozen)',8.8)
arrow([(92.5,37),(92.5,32.55)],GRN)
arrow([(82,9.75),(84,9.75),(84,43.5),(85.45,43.5)],GRN); ax.text(83.1,33,'reward r = ±1',fontsize=8.4,rotation=90,ha='center',va='center',color=GRN)
arrow([(92.5,22),(92.5,1.6),(31,1.6),(31,13.95)],GRN,1.8)
txt(56,3.1,'updated Q written back → later rankings',8.8,GRN)
box(41.5,5.0,21,6.0,'white',GREY,1.0)
txt(52,8.0,'C clean · A attack · F frozen\nS similarity only · D Q = 1',8.4)
fig.savefig(OUT/'system_architecture.png',dpi=400); fig.savefig(OUT/'system_architecture.pdf')
