"""The same prompts on any OpenAI-style server: x1 decode speed on four texts, then total speed with 1 to 4 streams.
usage: compare_servers.py URL/v1/chat/completions MODEL [STREAMS ...]   (STREAMS given: only those)
Another machine: run this file there over ssh, e.g. ssh HOST python3 - http://localhost:8088/v1/chat/completions deepseek-v4.1-flash < tools/compare_servers.py"""
import json,sys,threading,time,urllib.request,random
U,M=sys.argv[1],sys.argv[2]
P=["Write a short paragraph about the history of Rome.","Explain how a CPU cache works.","Write a Python function that parses a CSV file and returns a list of dicts.","Count from one to forty in words, separated by commas."]
def go(p,n,out,i):
    b={"model":M,"messages":[{"role":"user","content":p}],"max_tokens":n,"temperature":0,"stream":True,"stream_options":{"include_usage":True},"reasoning_effort":"none","chat_template_kwargs":{"thinking":False}}
    t0=time.time(); first=None; last=None; tk=0; txt=""
    with urllib.request.urlopen(urllib.request.Request(U,json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=600) as r:
        for l in r:
            l=l.decode().strip()
            if not l.startswith("data:") or l=="data: [DONE]": continue
            d=json.loads(l[5:])
            if d.get("usage"): tk=d["usage"]["completion_tokens"]
            if d.get("choices"):
                c=(d["choices"][0].get("delta") or {}); s=(c.get("content") or "")+(c.get("reasoning_content") or "")
                if s: last=time.time(); first=first or last; txt+=s
    out[i]=(tk,first,last,first-t0,txt)
ONLY=[int(x) for x in sys.argv[3:]]
for p in ([] if ONLY else P):
    r=[]
    for _ in range(2): o={}; go(p,160,o,0); r.append(o[0])
    print(f"{p[:24]:24s}",*(f"{a[0]} tok {(a[0]-1)/(a[2]-a[1]):5.1f} tok/s" for a in r),repr(r[0][4][:38]),flush=True)
S=["Tell me a long story about a lighthouse keeper.","Explain how photosynthesis works in detail.","Describe the history of the printing press.","Give me a detailed plan for a vegetable garden."]
for N in (ONLY or (1,2,3,4)):
    v=[]
    for _ in range(2):
        o={}; T=[threading.Thread(target=go,args=(f"{random.randrange(10**6)}. {S[i]}",192,o,i)) for i in range(N)]; [t.start() for t in T]; [t.join() for t in T]
        v.append(sum(x[0] for x in o.values())/(max(x[2] for x in o.values())-min(x[1] for x in o.values())))
    print(f"x{N}:",*(f"{x:.1f}" for x in v),"tok/s total",flush=True)
