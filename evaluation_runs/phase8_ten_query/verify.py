"""Offline: metrics per attempt, and every accepted quote checked against the raw India Code response."""
import json,re,html,pathlib
H=pathlib.Path(__file__).parent
norm=lambda t:re.sub(r"\^\d+|\W","",html.unescape(re.sub(r"<[^>]+>","",re.sub(r"<sup>.*?</sup>","",t,flags=re.S)))).lower()
out=[]
for d in sorted(H.glob("q*/attempt*")):
  r=json.load(open(d/"run.json"));s=json.load(open(d/"state.json"));h=json.load(open(d/"http.json"))
  raw={}
  for e in h:
    b=e.get("response_body")
    if "indiacode" in e["host"] and isinstance(b,dict):
      for o in b.get("_embedded",{}).get("searchResult",{}).get("_embedded",{}).get("objects",[]):
        it=o["_embedded"]["indexableObject"];n=it["metadata"].get("dc.identifier.section_page_note")
        if n:raw[it["uuid"]]=n[0]["value"]
  g=r["groq_requests"];ok=[x for x in g if x["status"]==200]
  row={"run":f"{r['id']}/{r['attempt']}","status":r["status"],"seconds":r["total_seconds"],"india":r["india_code_requests"],"india_errors":len(r["india_code_errors"]),
   "groq_total":len(g),"groq_200":len(ok),"groq_413":sum(x["status"]==413 for x in g),"groq_429":sum(x["status"]==429 for x in g),
   "tokens_in":sum(x["prompt_tokens"] for x in ok),"tokens_out":sum(x["completion_tokens"] for x in ok),
   "guardrail":["pass" if c["passed"] else "reject" for c in r["guardrail_checks"]],"lookups":len(s["retrieval"]["queue"]["lookups"]) if s["retrieval"] else 0,
   "attempts":[a["outcome"] for a in s["findings_diagnostics"]],"in_guardrail_http":sum(e["in_guardrail"] for e in h)}
  bad=[];n=0;texts={}
  if s["retrieval"]:
    for o in s["retrieval"]["outcomes"]:
      x=o["result"]
      if x and x["text"]:
        u=x["source_url"].rsplit("/",1)[1];texts[x["source_url"]]=raw.get(u)
        if norm(x["text"])!=norm(raw.get(u,"")):row.setdefault("text_differs",[]).append(x["requested_section"])
  if s["findings"]:
    f=s["findings"];row["answers"]=[q["status"] for q in f["question_results"]]
    url={(p["act_name"].rstrip("."),p["section"]):p["source_url"] for p in f["provisions"]}
    row["verification"]=sorted({p["verification_status"] for p in f["provisions"]})
    for q in f["question_results"]:
      for z in q["findings"]:
        n+=1;t=texts.get(url.get((z["act_name"].rstrip("."),z["section"])))
        if not t or norm(z["supporting_excerpt"]) not in norm(t):bad.append((q["question_id"],z["act_name"],z["section"]))
  row["quotes"]=n;row["quotes_not_in_raw"]=bad;out.append(row);print(json.dumps(row))
(H/"metrics.json").write_text(json.dumps(out,indent=1))
print("TOTAL seconds",round(sum(r["seconds"] for r in out)),"india",sum(r["india"] for r in out),"groq",sum(r["groq_total"] for r in out),"200",sum(r["groq_200"] for r in out),"413",sum(r["groq_413"] for r in out),"429",sum(r["groq_429"] for r in out),"tokens",sum(r["tokens_in"]+r["tokens_out"] for r in out),"quotes",sum(r["quotes"] for r in out),"bad",sum(len(r["quotes_not_in_raw"]) for r in out))
