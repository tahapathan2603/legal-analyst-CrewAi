"""LIVE: run ONE query of evaluation/cases/ through the whole Flow and record it. Nothing is injected and no behaviour is changed.
Usage: .venv/bin/python evaluation/run_live.py q01 FOLDER  -> saves FOLDER/q01/attemptN/, never overwrites. Exit 1 if the flow did not complete.
What CrewAI prints is saved (console.log) only if the run failed.
Request headers are never recorded; API keys and Groq organisation ids are redacted before writing."""
import os, sys, time, json, contextlib, datetime, hashlib, io
os.environ.update(CREWAI_DISABLE_TELEMETRY="true", OTEL_SDK_DISABLED="true", CREWAI_TRACING_ENABLED="false")
os.environ.setdefault("LLM_CACHE", "off")  # a live test must not be a replay
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import httpx
import src.tasks.legal_research as lr
from src.config.llm_errors import redact
from src.config.settings import get_settings
from src.flows.legal_research_flow import LegalResearchFlow

item = {k: v for k, v in json.loads((ROOT / "evaluation/cases" / f"{sys.argv[1]}.json").read_text()).items() if k in ("id", "category", "query")}
n = 1
SAVE = Path(sys.argv[2]).resolve()
MODEL_HOST = httpx.URL(get_settings().base_url).host  # the "groq" fields below hold whichever provider is configured
while (SAVE / item["id"] / f"attempt{n}").exists(): n += 1
OUT = SAVE / item["id"] / f"attempt{n}"; OUT.mkdir(parents=True)
fingerprint = hashlib.sha256(b"".join(p.read_bytes() for p in sorted((ROOT / "src").rglob("*.py")))).hexdigest()

http, checks, in_guardrail = [], [], [False]
t0 = time.perf_counter(); now = lambda: round(time.perf_counter() - t0, 2)
flow = LegalResearchFlow()
send = httpx.Client.send
def logged_send(self, request, **kw):
    e = {"n": len(http) + 1, "start": now(), "stage": flow.state.status, "in_guardrail": in_guardrail[0],
         "method": request.method, "host": request.url.host, "path": request.url.path, "params": dict(request.url.params)}
    http.append(e)
    groq = request.url.host == MODEL_HOST
    if groq: e["request_body"] = json.loads(request.content or b"{}")
    try: r = send(self, request, **kw)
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

import signal
class WatchdogTimeout(BaseException): pass
def _alarm(*_): raise WatchdogTimeout("run exceeded 600 s; stopped by the evaluation recorder")
signal.signal(signal.SIGALRM, _alarm); signal.alarm(600)
error, log, started = None, io.StringIO(), datetime.datetime.now().isoformat()
with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
    try: flow.kickoff(inputs={"query": item["query"]})
    except BaseException as x: error = f"{type(x).__name__}: {x}"
signal.alarm(0); total = now()
clean = redact
def save(name, text): (OUT / name).write_text(clean(text))
save("state.json", flow.state.model_dump_json(indent=1))
save("http.json", json.dumps(http, indent=1, ensure_ascii=False))
if error: save("console.log", log.getvalue())
groq = [e for e in http if e["host"] == MODEL_HOST]; ic = [e for e in http if "indiacode" in e["host"]]
def usage(e): return (e["response_body"].get("usage") or {}) if isinstance(e.get("response_body"), dict) else {}
summary = {**item, "attempt": n, "provider": get_settings().provider, "started": started, "source_sha256": fingerprint, "status": flow.state.status, "error": error,
  "total_seconds": total, "india_code_requests": len(ic), "india_code_errors": [[e["n"], e.get("status"), e.get("error")] for e in ic if e.get("status") != 200],
  "groq_requests": [{"stage": e["stage"], "status": e.get("status"), "seconds": e.get("seconds"), "error": e.get("error"), "retry_after": e.get("rate_headers", {}).get("retry-after"), "rate_headers": e.get("rate_headers"),
      **{k: usage(e).get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}} for e in groq],
  "calls_by_app": [c.model_dump() for c in flow.calls.calls], "waited_seconds": flow.calls.waited, "guardrail_checks": checks}
save("run.json", json.dumps(summary, indent=1, ensure_ascii=False))
print(clean(f"{item['id']} attempt{n} {total}s status={flow.state.status} india={len(ic)} groq={[(g['stage'], g['status'], g['total_tokens']) for g in summary['groq_requests']]} checks={[c['passed'] for c in checks]} error={(error or '')[:300]}"), flush=True)
sys.exit({"completed": 0, "needs_clarification": 0}.get(flow.state.status, 1))
