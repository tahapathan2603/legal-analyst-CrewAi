import json,re,html
s=json.load(open("state.json"));h=json.load(open("http.json"))
prompt="\n".join(m["content"] for m in [e for e in h if "groq" in e["host"]][-1]["request_body"]["messages"])
ws=lambda t:re.sub(r"\s+"," ",t).strip()
raw={}
for e in h:
  if "section_number:" in e["params"].get("query",""):
    objs=e["response_body"]["_embedded"]["searchResult"]["_embedded"]["objects"]
    for o in objs:
      it=o["_embedded"]["indexableObject"];raw[it["uuid"]]=it["metadata"]
strip=lambda t:re.sub(r"\s","",html.unescape(re.sub(r"<[^>]+>","",re.sub(r"<sup>.*?</sup>","",t,flags=re.S))))
blocks={}
N=lambda a:a.rstrip(".")
for m in re.finditer(r"^\[\d+\] act_name: (.*?) \| section: (\S+) .*?\ntext:\n(.*?)(?=\n\[INCOMPLETE|\n\n\[\d+\] act_name|\n\nPLAN LEADS)",prompt,re.S|re.M): blocks[N(m[1]),m[2]]=m[3]
for o in s["retrieval"]["outcomes"]:
  x=o["result"];t=blocks[N(x["requested_act"]),x["requested_section"]];md=raw[x["source_url"].rsplit("/",1)[1]]
  a=re.sub(r"\s|\^\d+","",x["text"]);b=strip(md["dc.identifier.section_page_note"][0]["value"])
  rep=next(p for p in s["findings"]["provisions"] if (N(p["act_name"]),p["section"])==(N(x["requested_act"]),x["requested_section"]))
  print(x["requested_section"],"shown",len(t),"/",len(x["text"]),"prefix",x["text"].startswith(t),"matches raw India Code",a==b,"title ok",rep["section_title"]==md["dc.title"][0]["value"],"url ok",rep["source_url"]==x["source_url"],"raw no.",md["dc.identifier.section_number"][0]["value"])
n=0
for q in s["findings"]["question_results"]:
  for f in q["findings"]:
    t=blocks[N(f["act_name"]),f["section"]];n+=1
    print(q["question_id"],f["section"],"exact" if f["supporting_excerpt"] in t else "exact ignoring line breaks" if ws(f["supporting_excerpt"]) in ws(t) else "MISMATCH")
print(n,"quotes")
