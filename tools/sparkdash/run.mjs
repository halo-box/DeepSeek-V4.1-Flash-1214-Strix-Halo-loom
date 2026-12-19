// sparkDash's own benchmark functions with Mia's published settings. usage: node run.mjs BASE_URL MODEL OUT.json SIZES REPS
// Setup: clone github.com/MiaAI-Lab/sparkDash into ref/sparkdash, install undici there, and append to PrefillBench.js
//   export { warmupPrefill as _warmupPrefill, calibrateOverhead as _calibrateOverhead };  and to DecodeBench.js  export { warmupDecode as _warmupDecode };
const ROOT=new URL("../../",import.meta.url).pathname, R=ROOT+"ref/sparkdash/server/collectors/";
process.env.BENCH_HISTORY_PATH=ROOT+".local/sd/h.json"; process.env.BENCH_ACTIVE_PATH=ROOT+".local/sd/a.json";
const P=await import(R+"PrefillBench.js"), D=await import(R+"DecodeBench.js"); const fs=await import("fs");
const [,,baseUrl,modelId,out,sizes,reps]=process.argv; const abortSignal=new AbortController().signal, o={baseUrl,modelId,abortSignal,apiKey:null}, res={prefill:[],decode:[]};
await P._warmupPrefill(o); const ov=await P._calibrateOverhead(o); console.log(`overhead ${ov} ms`);
for (const t of sizes.split(",").filter(Boolean).map(Number)) { const r=await P.runPrefillMeasured({...o,targetTokens:t},ov); res.prefill.push(r);
  console.log(`prefill ${t}: ${r.promptTokens} tokens, ${r.prefillTps} tok/s, TTFT ${r.ttftMs} ms, cached ${r.cachedTokens}${r.error?" ERROR "+r.error:""}`); }
const s={...o,promptType:"prose",temperature:1,thinking:true,topK:20};
await D._warmupDecode(s);
for (let k=0;k<Number(reps);k++) for (const concurrency of [1,2,3,4]) { const w=await D.runConcurrencyWave({...s,concurrency,maxTokens:400}); res.decode.push(w);
  console.log(`decode x${concurrency}: ${w.aggregateDecodeTps} tok/s total, ${w.medianDecodeTps} each, TTFT ${w.medianTtftMs} ms, tokens ${w.streams?.map?.(x=>x.decodeTokens??x.completionTokens)}${w.error?" ERROR "+w.error:""}`); }
fs.writeFileSync(out,JSON.stringify(res)); process.exit(0);
