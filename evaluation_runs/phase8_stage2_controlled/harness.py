"""Phase 8 CONTROLLED DOWNSTREAM TEST: hand-written ResearchPlan, no Query Analyst. Observe one live run of
discover -> retrieve -> findings. Records; changes no behaviour. Never records headers."""
import os, sys, time, json, contextlib, datetime
os.environ.update(CREWAI_DISABLE_TELEMETRY="true", OTEL_SDK_DISABLED="true", CREWAI_TRACING_ENABLED="false")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from pathlib import Path
import httpx
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
import src.tasks.legal_research as lr
from src.flows.legal_research_flow import LegalResearchFlow
from src.tools.statute_retrieval_tool import StatuteRetrievalTool

from src.schemas.research_plan import ResearchPlan
PLAN_JSON = (OUT.parent / "controlled_plan.json").read_text()
plan = ResearchPlan.model_validate_json(PLAN_JSON); QUERY = plan.original_query
http, checks, in_guardrail = [], [], [False]
t0 = time.perf_counter(); now = lambda: round(time.perf_counter() - t0, 2)
tool = StatuteRetrievalTool(); flow = LegalResearchFlow(statute_tool=tool)

send = httpx.Client.send
def logged_send(self, request, **kw):
    e = {"n": len(http) + 1, "start": now(), "stage": flow.state.status, "in_guardrail": in_guardrail[0],
         "method": request.method, "host": request.url.host, "path": request.url.path, "params": dict(request.url.params)}
    http.append(e)
    groq = "groq" in request.url.host
    if groq: e["request_body"] = json.loads(request.content or b"{}")
    try:
        r = send(self, request, **kw)
    except Exception as x:
        e.update(error=f"{type(x).__name__}: {x}", seconds=round(now() - e["start"], 2)); raise
    e.update(status=r.status_code, seconds=round(now() - e["start"], 2))
    if groq: e["rate_headers"] = {k: v for k, v in r.headers.items() if k.startswith("x-ratelimit") or k == "retry-after"}
    try: e["response_body"] = r.json()
    except Exception: e["response_body"] = r.text[:3000] if r.is_stream_consumed or r.is_closed else None
    return r
httpx.Client.send = logged_send

make = lr.make_findings_guardrail
def observed(*a, **k):
    inner = make(*a, **k)
    def guardrail(output):
        in_guardrail[0] = True; s = now()
        try: ok, value = inner(output)
        finally: in_guardrail[0] = False
        checks.append({"at": s, "passed": ok, "feedback": None if ok else value}); return ok, value
    return guardrail
lr.make_findings_guardrail = observed

error = None
with open(OUT / "console.log", "w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
    try:
        flow.state.query, flow.state.plan = QUERY, plan
        flow.research_plan(flow.retrieve_provisions(flow.discover_provisions(plan)))
    except BaseException as x: error = f"{type(x).__name__}: {x}"
total = now()
assert flow.state.plan.model_dump_json(indent=1) == PLAN_JSON, 'plan changed during the run'
key = os.environ.get("GROQ_API_KEY", "\0")
def save(name, text):
    assert key not in text and "gsk_" not in text, f"secret in {name}"
    (OUT / name).write_text(text)
save("state.json", flow.state.model_dump_json(indent=1))
save("http.json", json.dumps(http, indent=1, ensure_ascii=False))
save("run.json", json.dumps({"date": datetime.datetime.now().isoformat(), "query": QUERY, "total_seconds": total,
     "error": error, "guardrail_checks": checks, "tool_calls": [[r.requested_act, r.requested_section, r.retrieval_status] for r in tool.results]}, indent=1))
c = (OUT / "console.log").read_text()
if key in c or "gsk_" in c: (OUT / "console.log").write_text(c.replace(key, "[REDACTED]")); print("console redacted")
print("total", total, "status", flow.state.status, "error", error)
for e in http:
    u = (e.get("response_body") or {}).get("usage") if isinstance(e.get("response_body"), dict) else None
    print(e["n"], e["start"], e["stage"], e["host"], e.get("status"), e["seconds"], (e["params"].get("query") or "")[:150], {k: u[k] for k in ("prompt_tokens","completion_tokens","total_tokens")} if u else "", e.get("error", ""), e.get("rate_headers",{}).get("retry-after",""))
for c in checks: print("CHECK", c)
