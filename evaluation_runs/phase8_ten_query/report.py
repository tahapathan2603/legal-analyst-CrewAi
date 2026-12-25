"""Print one saved attempt for review: report.py q01 [attempt1]"""
import json,sys,pathlib
d=pathlib.Path(__file__).parent/sys.argv[1]/(sys.argv[2] if len(sys.argv)>2 else "attempt1")
s=json.load(open(d/"state.json"));r=json.load(open(d/"run.json"));h=json.load(open(d/"http.json"))
print("STATUS",s["status"],r["total_seconds"],"s |",s["failed_step"],"|",s["error"])
for e in h:
  if "groq" in e["host"]:
    b=e.get("response_body");u=b.get("usage") if isinstance(b,dict) else None
    print(" GROQ",e["start"],e["stage"],e.get("status"),e.get("seconds"),"retry-after",e.get("rate_headers",{}).get("retry-after"),"remaining",e.get("rate_headers",{}).get("x-ratelimit-remaining-tokens"),"max_out",e["request_body"].get("max_completion_tokens"),"chars",sum(len(str(m["content"])) for m in e["request_body"]["messages"]),u and (u["prompt_tokens"],u["completion_tokens"]), "" if u else str(b)[:330])
p=s["plan"]
if p:
  print("JURIS",p["jurisdiction"],"|",p["jurisdiction_basis"]);
  for k in("facts_provided","assumptions","information_gaps"):print(k.upper(),json.dumps(p.get(k),ensure_ascii=False))
  for i in p["legal_issues"]:print("ISSUE",json.dumps(i,ensure_ascii=False))
  for l in p["provision_leads"]:print("LEAD",l["act"],l["section"],l["origin"],l["confidence"],"|",l["reason"])
  for q in p["research_questions"]:print("RQ",json.dumps(q,ensure_ascii=False))
for l in (s["discovery"] or {}).get("leads",[]):
  x=l["result"];print("DISC",l["lead_act"],"|",x and x["discovery_status"],"|",x and x["act_name"],"|",x and x["message"],"|",l["skipped_reason"],"| terms",l["terms"])
  for c in l.get("decisions",[]):print("   dec",json.dumps(c,ensure_ascii=False)[:260])
if s["retrieval"]:
  for o in s["retrieval"]["outcomes"]:
    q=o["lookup"];x=o["result"];print("Q",q["position"],q["act_name"],q["section"],"|",q["origin"],q["suggestion_check"],"|",q["priority"],"|",x and x["retrieval_status"],"|",x and x["section_title"],o["error"] or "")
  print("SKIPPED",[(k["act_name"][:30],k["section"],k["origin"],k["reason"]) for k in s["retrieval"]["queue"]["skipped"]])
for a in s["findings_diagnostics"]:
  print("ATTEMPT",a["attempt"],a["outcome"],"est",a["estimated_tokens"],"budget",a["text_budget"],a["error"] and a["error"][:250])
  for f in a["feedback"]:print("   FEEDBACK",f)
if s["findings_diagnostics"]:
  for v in s["findings_diagnostics"][-1]["evidence"]:print("EV",v["act_name"][:40],v["section"],f"{v['shown_chars']}/{v['total_chars']}","complete" if v["text_complete"] else "partial","shown",v["shown_units"],"omitted",v["omitted_units"],"|",v["question_ids"])
def res(f):
  for q in f["question_results"]:
    print("\nANS",q["question_id"],q["status"],"|",q.get("question"),"| reason:",q["unanswered_reason"])
    for z in q["findings"]:print("  -",z.get("act_name"),z.get("section"),"|",z.get("statement"),"\n      QUOTE",z.get("supporting_excerpt"))
if s["findings"]:res(s["findings"]);print("LIMITS",s["findings"]["limitations"])
else:
  for a in s["findings_diagnostics"]:
    if a["rejected_output"]:
      print("\n### REJECTED ANSWER attempt",a["attempt"]);o=a["rejected_output"]
      try:res(o)
      except Exception:print(json.dumps(o)[:4000])
