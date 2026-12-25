"""Which earlier completion does each Groq size refusal equal? refused size - prompt = reserve."""
import json,re,datetime,pathlib
H=pathlib.Path(__file__).parent; rows=[]
for d in sorted(H.glob("q*/attempt*"),key=lambda d:json.load(open(d/"run.json"))["started"]):
  t0=datetime.datetime.fromisoformat(json.load(open(d/"run.json"))["started"])
  for e in json.load(open(d/"http.json")):
    if "groq" not in e["host"]:continue
    b=e.get("response_body") or {};u=b.get("usage") if isinstance(b,dict) else None;m=re.search(r"Requested (\d+)",str(b))
    rows.append((d.parent.name+"/"+d.name[-1],t0+datetime.timedelta(seconds=e["start"]),e["status"],json.dumps(e["request_body"]["messages"]),u,int(m[1]) if m else None))
prompts={r[3]:r[4]["prompt_tokens"] for r in rows if r[4]};done=[];tot=match=0
for q,t,s,body,u,r in rows:
  if u:done.append((u["completion_tokens"],t));continue
  p=prompts.get(body)
  if p is None:continue
  tot+=1;hit=[(c,round((t-x).total_seconds()/60,1)) for c,x in done if c==r-p];match+=bool(hit)
  print(q,s,"quoted",r,"prompt",p,"reserve",r-p,"= completion from",f"{hit[-1][1]} min earlier" if hit else "no earlier completion (default)")
print(f"{match} of {tot} refusals with a known prompt size match an earlier completion exactly")
