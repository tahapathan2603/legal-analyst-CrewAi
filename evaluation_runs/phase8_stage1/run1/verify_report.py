import json,re,html
s=json.load(open("state.json"));h=json.load(open("http.json"))
p=s["plan"]
print("JURIS",p["jurisdiction"],p["jurisdiction_basis"])
for k in("facts_provided","assumptions","information_gaps","key_concepts"):print(k,json.dumps(p.get(k),ensure_ascii=False))
for i in p["legal_issues"]:print("ISSUE",i)
for l in p["provision_leads"]:print("LEAD",l)
for q in p["research_questions"]:print("RQ",q)
print("DISCOVERY",json.dumps(s["discovery"]),s["discovery_error"])
r=s["retrieval"]
for o in r["outcomes"]:
  x=o["result"];print("LOOKUP",o["lookup"],x["retrieval_status"],x["section_title"],len(x["text"] or""),x["source_url"],x["verification_status"],o["duplicate_of"],o["error"])
print("SKIPPED",r["queue"]["skipped"])
for d in s["findings_diagnostics"]:print("DIAG",{k:v for k,v in d.items()})
g=[e for e in h if "groq" in e["host"]]
for e in g:
  b=e["response_body"];print("GROQ",e["status"],e["rate_headers"],b.get("usage") or b, b.get("choices",[{}])[0].get("finish_reason") if "choices" in b else "", "req chars",len(json.dumps(e["request_body"])))
prompt="\n".join(m["content"] for m in g[-1]["request_body"]["messages"])
print("identical retry body:",g[1]["request_body"]==g[2]["request_body"])
print("india requests in guardrail/after retrieval:",[e["n"] for e in h if "indiacode" in e["host"] and (e["in_guardrail"] or e["stage"]!="retrieving")])
raw={}
for e in h:
  if "section_number:" in e["params"].get("query",""):
    it=e["response_body"]["_embedded"]["searchResult"]["_embedded"]["objects"][0]["_embedded"]["indexableObject"];raw[it["uuid"]]=it
squash=lambda t:re.sub(r"\s|\^\d+","",html.unescape(re.sub(r"<[^>]+>","",t)))
blocks={}
for b in re.split(r"\n\n(?=\[\d+\] act_name:|PLAN LEADS)",prompt):
  m=re.match(r"\[\d+\] act_name: (.*?) \| section: (\S+)",b)
  if m:
    t=b.split("text:\n",1)[1].split("\n[INCOMPLETE")[0];blocks[m[1],m[2]]=t
    x=next(o["result"] for o in r["outcomes"] if o["result"]["requested_section"]==m[2] and o["result"]["requested_act"]==m[1])
    u=x["source_url"].rsplit("/",1)[1]
    print("BLOCK",m[1],m[2],"shown",len(t),"of",len(x["text"]),"prefix of retrieved:",x["text"].startswith(t),"| retrieved==raw IC:",squash(x["text"])==squash(raw[u]["metadata"]["dc.identifier.section_page_note"][0]["value"]),"| raw sec",raw[u]["metadata"]["dc.identifier.section_number"][0]["value"])
f=s["findings"]
print("reported",[(q["act_name"],q["section"],q["retrieval_status"],q["origin"],q["from_plan"],q["verification_status"],q["text_complete"],q["source_url"],q["note"]) for q in f["provisions"]])
for q in f["question_results"]:
  print("\nQ",q["question_id"],q["status"],q["question"],"| reason:",q["unanswered_reason"])
  for z in q["findings"]:
    t=blocks.get((z["act_name"],z["section"]),"")
    print("  -",z["act_name"],z["section"],"EXACT" if z["supporting_excerpt"] in t else "NOT-EXACT",json.dumps(z,ensure_ascii=False))
print("LIMITS",f["limitations"])
print("\nPROMPT MATERIAL\n",prompt[prompt.index("RETRIEVED PROVISIONS (exact"):prompt.index("How to work")])
