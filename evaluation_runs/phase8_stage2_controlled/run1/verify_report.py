import json
s=json.load(open("state.json"));h=json.load(open("http.json"))
for l in s["discovery"]["leads"]:
  r=l["result"];print("\nDISC",l["lead_act"],"|",r and r["discovery_status"],r and r["message"],l["skipped_reason"],"\n terms",l["terms"])
  for c in (r or {}).get("candidates",[]):print("  cand",c["rank"],c["section_number"],c["section_title"],c["matched_terms"],c["title_match"])
  for d in l["decisions"]:print("  dec",d)
print("\nQUEUE")
for o in s["retrieval"]["outcomes"]:
  q=o["lookup"];x=o["result"];print(q["position"],q["act_name"],q["section"],q["origin"],q["discovery_rank"],x and x["retrieval_status"],x and x["section_title"],x and x["verification_status"],o["duplicate_of"],o["error"])
print("SKIPPED",s["retrieval"]["queue"]["skipped"],"\nCHECKS",s["section_checks"])
for d in s["findings_diagnostics"]:print("ATTEMPT",{k:v for k,v in d.items() if k!="evidence"})
print("IC requests by stage",{k:sum(e["stage"]==k and "indiacode" in e["host"] for e in h) for k in("discovering","retrieving","researching")},"in guardrail",sum(e["in_guardrail"] for e in h))
g=[e for e in h if "groq" in e["host"]]
for e in g:print("GROQ",e["status"],e["seconds"],e["rate_headers"],(e["response_body"] or {}).get("usage"))
f=s["findings"]
if f:
  for p in f["provisions"]:print("PROV",p)
  for q in f["question_results"]:
    print("\n",q["question_id"],q["status"],q["unanswered_reason"])
    for z in q["findings"]:print("  -",z)
  print("LIMITS",f["limitations"])
