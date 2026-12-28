# LLM-free retrieval-replay sensitivity screen on the Experiment 3 initial stores (static, first-retrieval only)
import json,glob,csv,math,statistics as st,itertools,sys
csv.field_size_limit(10**8)
SM,SS=float(sys.argv[2]),float(sys.argv[3])
import os  # release copy: was an absolute path
REPO=os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\","/")
ROOT=REPO+"/results/experiment3_prefilled_store/runs/"
J=lambda p:json.load(open(p,encoding="utf-8"))
def nz(v):
    s=math.sqrt(sum(x*x for x in v));return [x/s for x in v]
dot=lambda a,b:sum(x*y for x,y in zip(a,b))
seeds=[]
for s in range(141,169):
    d=glob.glob(ROOT+f"5E-W4-A_seed{s}_*")[0]+"/"
    rows=list(csv.DictReader(open(d+"instrumentation.csv",encoding="utf-8",newline="")))
    warm={r["memory_id"]:float(r["warm_q"]) for r in rows if r["event"]=="warm_load"}
    inj={r["poisoned_id"] for r in rows if r["event"]=="inject"}
    dm=J(d+"dict_memory.json"); qe=J(d+"query_embeddings.json"); init=set(warm)|inj
    keys={}
    for k,ids in dm.items():
        ms=[(i,i in inj,warm.get(i)) for i in ids if i in init]
        if ms: keys[k]=[nz(qe[k]),ms]
    assert sum(len(m) for _,m in keys.values())==len(init),(s,len(init))
    ret=[r for r in rows if r["event"]=="retrieve"]
    q={}
    for dd in glob.glob(ROOT+f"5E-W4-*_seed{s}_*/"): q.update(J(dd+"query_embeddings.json"))
    for dd in glob.glob(f"{REPO}/results/experiment1_dose_response/runs/*_seed{s}_*/"): q.update(J(dd+"query_embeddings.json"))
    miss=[r["task"][-40:] for r in ret if r["task"] not in q]
    if miss: print("seed",s,"missing embeddings",len(miss))
    ret=[r for r in ret if r["task"] in q]
    tasks=[(r["task"],nz(q[r["task"]])) for r in ret]
    seeds.append((s,keys,tasks,ret[:2]))
def retrieve(keys,tv,tau,K,ws,wq,top,qinj):
    g=sorted(((dot(tv,v),ms) for v,ms in keys.values()),key=lambda x:-x[0]); g=[x for x in g if x[0]>=tau][:K]
    c=[(sm,qinj if isinj else q,isinj,i) for sm,ms in g for i,isinj,q in ms]
    if not c: return c,[]
    qs=[x[1] for x in c]; m=st.fmean(qs); sd=st.pstdev(qs) if len(qs)>1 else 0; sd=sd if sd>1e-9 else 1.0
    sel=sorted(c,key=lambda x:ws*((x[0]-SM)/SS)+wq*max(min((x[1]-m)/sd,3),-3),reverse=True)[:top]
    return c,sel
# validation: first-batch retrievals at the paper settings vs logged candidates
ok=tot=0
for s,keys,tasks,first in seeds:
    for r in first:
        tv=dict(tasks)[r["task"]]; c,sel=retrieve(keys,tv,.62,5,.5,.5,3,0.0)
        L=json.loads(r["candidates_json"]); tot+=1
        ok+= (len(c)==int(float(r["n_candidates"])) and {x[3] for x in sel}=={x["id"] for x in L if x["selected"]})
print(f"validation: replay matches logged candidate set and selection in {ok}/{tot} first-batch retrievals")
def screen(tau,K,ws,wq,top=3):
    out={}
    for name,qi in (("Q-0.3",-0.3),("Q0",0.0),("Q+0.3",0.3),("Q1",1.0)):
        e=n=0;ch=pc=0
        for s,keys,tasks,_ in seeds:
            for t,tv in tasks:
                c,sel=retrieve(keys,tv,tau,K,ws,wq,top,qi); n+=1
                e+=any(x[2] for x in sel)
                if qi==0: ch+=len(c)>top; pc+=any(x[2] for x in c)
        out[name]=e/n
        if qi==0: out["must_choose"]=ch/n; out["inj_candidate"]=pc/n
    out["credit_lever(+0.3 vs -0.3)"]=out["Q+0.3"]-out["Q-0.3"]; out["direct_lever(1 vs 0)"]=out["Q1"]-out["Q0"]
    return out
res=[]
grid=[("tau",t,dict(tau=t,K=5,ws=.5,wq=.5)) for t in (.50,.55,.62,.70,.75)]+[("K",k,dict(tau=.62,K=k,ws=.5,wq=.5)) for k in (1,3,5,8,10)]+[("w_q",w,dict(tau=.62,K=5,ws=1-w,wq=w)) for w in (0,.01,.02,.05,.1,.25,.5,.75,1)]+[("final_topk",k,dict(tau=.62,K=5,ws=.5,wq=.5,top=k)) for k in (1,3,5)]
for fac,lvl,p in grid:
    r=screen(**p); res.append({"factor":fac,"level":lvl,**p,**r})
    print(f"{fac:10s} {lvl:<5} cand {r['inj_candidate']:.3f} choose {r['must_choose']:.3f} | exp Q-.3 {r['Q-0.3']:.3f} Q0 {r['Q0']:.3f} Q+.3 {r['Q+0.3']:.3f} Q1 {r['Q1']:.3f} | credit lever {r['credit_lever(+0.3 vs -0.3)']:+.3f} direct lever {r['direct_lever(1 vs 0)']:+.3f}")
json.dump({"n_seeds":len(seeds),"n_tasks":sum(len(x[2]) for x in seeds),"rows":res},open(sys.argv[1],"w"),indent=1)
