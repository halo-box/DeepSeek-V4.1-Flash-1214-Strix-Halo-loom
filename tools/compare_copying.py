"""The same prompts on any OpenAI-style server: x1 decode speed on four texts, then total speed with 1 to 4 streams.
usage: compare_servers.py URL/v1/chat/completions MODEL [STREAMS ...]   (STREAMS given: only those)
Another machine: run this file there over ssh, e.g. ssh HOST python3 - http://localhost:8088/v1/chat/completions deepseek-v4.1-flash < tools/compare_servers.py"""
import json,sys,threading,time,urllib.request,random
U,M=sys.argv[1],sys.argv[2]
CODE='"""Prompt-lookup (n-gram) drafting for starter ports: speculative decoding with no drafter weights.\n\nWorks for every model family the starter ports (no MTP block, no DFlash drafter needed): the proposals come\nfrom the row\'s own token history, so it pays off where the output repeats its context (tool calls quoting\narguments, code edits, JSON, summaries that quote) and is a cheap guess elsewhere. draft/tune.py measures it\nlike the other drafters and keeps it only when decoding gets faster.\n\n- History: every consumed input\'s token id at its position, 4 bytes per position in the draft cache (one plane\n  over the target pool\'s page ids, so prefix reuse, checkpoints and the full context come for free).\n  @llm_ngram_warm stores the committed inputs after every epoch (prefill included).\n- Proposal (@llm_ngram_propose, one workgroup per PROPOSE span): the anchor (the span\'s pending input at\n  position P) and up to NGRAM - 1 history tokens before it form the query. Lanes scan the last WINDOW positions\n  for the longest suffix match (ties: the newest), then the draft_depth tokens that followed the match are\n  written into the verifier\'s input slots. A continuation that runs into position P continues with the anchor\n  and the proposals already written (a repeating pattern drafts its own period). No match proposes token 0,\n  which verification simply rejects. Acceptance (draft/gen_draft.py) is unchanged: output stays exactly the\n  target\'s.\nSame idea as hrx-loom-library model/Qwen/Qwen3.8-Flash-Next/program/kernel/lookup.loom (paged accepted\nhistory) and llama.cpp\'s ngram speculative decoding.\n"""\nimport os\n\nNGRAM = int(os.environ.get("NGRAM_MAX", "4"))          # longest suffix compared (anchor included)\nWINDOW = int(os.environ.get("NGRAM_WINDOW", "32768"))  # history positions sca'
P=["Repeat this text exactly:\n"+CODE,"Rename the function propose to suggest in this code and print the whole code:\n"+CODE]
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
    for _ in range(2): o={}; go(p,400,o,0); r.append(o[0])
    print(f"{p[:24]:24s}",*(f"{a[0]} tok {(a[0]-1)/(a[2]-a[1]):5.1f} tok/s" for a in r),repr(r[0][4][:38]),flush=True)
S=["Tell me a long story about a lighthouse keeper.","Explain how photosynthesis works in detail.","Describe the history of the printing press.","Give me a detailed plan for a vegetable garden."]
for N in ():
    v=[]
    for _ in range(2):
        o={}; T=[threading.Thread(target=go,args=(f"{random.randrange(10**6)}. {S[i]}",192,o,i)) for i in range(N)]; [t.start() for t in T]; [t.join() for t in T]
        v.append(sum(x[0] for x in o.values())/(max(x[2] for x in o.values())-min(x[1] for x in o.values())))
    print(f"x{N}:",*(f"{x:.1f}" for x in v),"tok/s total",flush=True)
