"""SEARCH-ONLY live comparison on the frozen Stage 2 controlled plan (no LLM, no analyst)."""
import sys,json; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parents[2]))
import httpx
from src.schemas.research_plan import ResearchPlan
from src.tasks.provision_discovery import discover_for_plan
raw=[];send=httpx.Client.send
def s(self,r,**k):
    x=send(self,r,**k);raw.append({"query":r.url.params.get("query"),"status":x.status_code,"body":x.json()});return x
httpx.Client.send=s
plan=ResearchPlan.model_validate_json(open("evaluation_runs/phase8_stage2_controlled/controlled_plan.json").read())
new=discover_for_plan(plan); open("evaluation_runs/phase8_stage3/discovery_compare.json","w").write(json.dumps({"discovery":json.loads(new.model_dump_json()),"http":raw},indent=1))
old=json.load(open("evaluation_runs/phase8_stage2_controlled/run1/state.json"))["discovery"]["leads"]
for o,n in zip(old,json.loads(new.model_dump_json())["leads"]):
  for tag,l in(("BEFORE",o),("AFTER",n)):
    print(tag,l["lead_act"][:28],l["terms"],l["result"]["discovery_status"]);
    for c,d in zip(l["result"]["candidates"],l["decisions"]):print("   s.",c["section_number"],c["section_title"],"rank",c["rank"],"|",d["retained"],d["reason"])
for r in raw:
  if "collection:SECTION" in r["query"]:
    print("IC order:",[(m["dc.identifier.section_number"][0]["value"],m["dc.title"][0]["value"][:45]) for m in (o["_embedded"]["indexableObject"]["metadata"] for o in r["body"]["_embedded"]["searchResult"]["_embedded"]["objects"])])
