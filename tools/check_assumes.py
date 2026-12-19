"""Turns index.assume on values that come from memory into sanitizer.assert.value. usage: gen.py IN OUT"""
import re,sys
s=open(sys.argv[1]).read(); n=0; per={}
SPLIT=re.compile(r"(%\w+(?:, %\w+)*) = (?=[a-z])"); VAR=re.compile(r"%\w+")
def body(t):
    global n
    head=t.split("\n",1)[0]; name=re.search(r"@(\w+)\(",head).group(1)
    tainted=set(re.findall(r"(%\w+): (?:index|i32|i64)",t.split("{\n",1)[0])) if head.startswith("func.def") else set()
    parts=SPLIT.split(t); defs=list(zip(parts[1::2],(p.split("\n",1)[0] for p in parts[2::2])))
    while True:
        before=len(tainted)
        for lhs,rhs in defs:
            if rhs.startswith(("view.load","func.call")) or (rhs.startswith(("index.","scalar.","scf.select")) and not tainted.isdisjoint(VAR.findall(rhs))): tainted|=set(VAR.findall(lhs))
        if len(tainted)==before: break
    if name.startswith("x3mq_") or "readonly" in head: return t   # experts of prompts of 64+ tokens: not in the crashing requests
    def sub(a):
        global n
        res,x,pred,ty=a.groups()
        if x not in tainted: return a.group(0)
        n+=1; per[name]=per.get(name,0)+1
        more=[v for v in dict.fromkeys(VAR.findall(pred)) if v!=x]
        vs=[x]+more
        return f"{', '.join(f'%chk{n}_{i}' for i in range(len(vs)))} = sanitizer.assert.value {', '.join(vs)} [{pred}] : {', '.join([ty]*len(vs))} {a.group(0)}"
    return re.sub(r"(%\w+) = (?:index|scalar)\.assume (%\w+) \[((?:[^\[\]\n])*)\] : (index|offset|i32|i64)",sub,t)
def whole(t):
    """Only the body after a kernel's launch header; launch configurations must stay free of effects."""
    if not t.startswith("kernel.def"): return body(t)
    k=t.find("\n} launch(")
    if k<0: return t
    head=t.split("\n",1)[0]+"\n"; return t[:k]+body(head+t[k:])[len(head):]
out=[]; at=0
for m in re.finditer(r"^(?:kernel|func)\.def [^\n]*\n",s,re.M):
    if m.start()<at: continue
    e=s.find("\n}\n",m.start())+3
    out+= [s[at:m.start()],whole(s[m.start():e])]; at=e
out.append(s[at:]); open(sys.argv[2],"w").write("".join(out)); print(n,"checks in",len(per),"functions"); print(sorted(per.items(),key=lambda x:-x[1])[:50])
