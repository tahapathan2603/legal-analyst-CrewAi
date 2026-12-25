"""READ-ONLY India Code coverage checks (no LLM). Not part of any query run."""
import sys;sys.path.insert(0,".")
from src.tools import india_code as ic
from src.tools.india_code_discovery import discover_sections
c=ic._new_client()
def show(q,n=8):
    try:r=ic._search(c,q,n)
    except Exception as x:return print("  ERR",x)
    for i in r[:n]:print("   ",{k:(ic._meta(i,k) or "")[:90] for k in("dc.identifier.collection","dc.title","dc.identifier.section_number","dc.identifier.state_name","dc.identifier.act_id")})
    if not r:print("    none")
print("ACT LOOKUPS (the app's own find_act)")
for a in ["Industrial Disputes Act, 1947","Industrial Relations Code, 2020","The Code on Wages, 2019","Code on Social Security, 2020","Payment of Gratuity Act, 1972","Occupational Safety, Health and Working Conditions Code, 2020","Limitation Act, 1963","Specific Relief Act, 1963","Registration Act, 1908","Consumer Protection Act, 2019","Maharashtra Shops and Establishments (Regulation of Employment and Conditions of Service) Act, 2017"]:
    try:
        act,_=ic.find_act(c,a);print(" FOUND",a,"->",ic._meta(act,"dc.title"),ic._meta(act,"dc.identifier.act_id"))
    except Exception as x:print(" ----",a,"->",type(x).__name__,str(x)[:110])
for t in ['Industrial Disputes','Industrial Relations','Gratuity','Shops and Establishments']:
    print("TITLE any state:",t);show(f'dc.identifier.collection:ACT AND dc.title:"{t}"')
act,_=ic.find_act(c,"Limitation Act, 1963");aid=ic._meta(act,"dc.identifier.act_id")
print("LIMITATION: non-section items / schedule");show(f"dc.identifier.act_id:{aid} AND NOT dc.identifier.collection:SECTION");show(f'dc.identifier.act_id:{aid} AND "money lent"')
for n in("3","5"):
    r=ic.retrieve_statute("Limitation Act, 1963",n);print("  s.",n,r.section_title)
for n in("10","16","20","21","22"):
    r=ic.retrieve_statute("Specific Relief Act, 1963",n);print("  SRA s.",n,r.section_title,len(r.text or ""))
for n in("34","35","38","39","41","47","58","67","69"):
    r=ic.retrieve_statute("Consumer Protection Act, 2019",n);print("  CPA s.",n,r.section_title,len(r.text or ""))
for n in("2","25F","70"):
    r=ic.retrieve_statute("Industrial Relations Code, 2020",n);print("  IRC s.",n,r.retrieval_status,r.section_title)
