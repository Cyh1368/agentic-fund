#!/usr/bin/env python3
"""Graphical dashboard + control panel for the trading agent.

This is a thin web front-end over the SAME shared SQLite tables the agent
uses (the "bridge contract"): it READS outputs (events, positions, trades,
pnl, theses, approvals) and WRITES inputs (commands + approval decisions).
It does not import the orchestrator and never places orders itself, so it
can run alongside `scripts/run.py` against the same database.

    python scripts/server.py                 # http://127.0.0.1:8099
    python scripts/server.py --port 8080 --host 0.0.0.0

Inputs you can give from the UI:
  - Commands: pause / resume / halt / flatten_request  -> `commands` table
  - Approvals: approve / reject a pending trade         -> `approvals` table
The running agent picks both up on its next cycle.
"""
import argparse

import _bootstrap  # noqa: F401

from flask import Flask, jsonify, request

from config.settings import load_settings
from src.data.store import Store
from src.agents.llm import LLMClient, BudgetExceeded
from src.journal.explain import explain_thesis

app = Flask(__name__)
STORE: Store = None  # set in main()
LLM: LLMClient = None  # set in main(); generates decision narratives on demand

VALID_COMMANDS = {"pause", "resume", "halt", "flatten_request", "settle",
                  "set_strategy", "focus_market", "clear_focus"}

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Agentic Fund — Dashboard</title>
<style>
  :root { color-scheme: dark; }
  body { font: 13px/1.4 ui-monospace,Menlo,Consolas,monospace; margin:0;
         background:#0d1117; color:#c9d1d9; }
  header { display:flex; align-items:center; gap:18px; padding:10px 16px;
           background:#161b22; border-bottom:1px solid #30363d; flex-wrap:wrap; }
  h1 { font-size:15px; margin:0; color:#58a6ff; }
  .stat { color:#8b949e; } .stat b { color:#c9d1d9; }
  .controls button { font:inherit; cursor:pointer; border:1px solid #30363d;
           background:#21262d; color:#c9d1d9; padding:5px 10px; border-radius:6px; }
  .controls button:hover { border-color:#58a6ff; }
  .controls button.halt { color:#f85149; border-color:#f85149; }
  main { display:grid; grid-template-columns: 1fr 1fr; gap:14px; padding:14px; }
  section { background:#161b22; border:1px solid #30363d; border-radius:8px; padding:10px; }
  section.wide { grid-column:1 / -1; }
  h2 { font-size:12px; text-transform:uppercase; letter-spacing:.05em;
       color:#8b949e; margin:0 0 8px; }
  table { width:100%; border-collapse:collapse; }
  th,td { text-align:left; padding:3px 6px; border-bottom:1px solid #21262d;
          white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  th { color:#8b949e; font-weight:normal; }
  .log { max-height:340px; overflow:auto; }
  .lvl-info{color:#7ee787} .lvl-warning{color:#d29922} .lvl-critical{color:#f85149;font-weight:bold}
  .kind { color:#8b949e; }
  .approve { color:#7ee787; border-color:#238636!important; }
  .reject  { color:#f85149; border-color:#f85149!important; }
  .muted { color:#6e7681; }
  select { background:#21262d; color:#c9d1d9; border:1px solid #30363d; border-radius:5px; }
  #theses td:last-child { white-space:normal; max-width:560px; }
  .why { color:#adbac7; }
  .explain-btn { font:inherit; cursor:pointer; border:1px solid #30363d;
           background:#21262d; color:#58a6ff; padding:2px 8px; border-radius:5px; }
</style></head>
<body>
<header>
  <h1>⚡ Agentic Fund</h1>
  <span class="stat">equity <b id="equity">—</b></span>
  <span class="stat">realized/day <b id="rpnl">—</b></span>
  <span class="stat">open <b id="nopen">—</b></span>
  <span class="stat">LLM spend <b id="spend">—</b></span>
  <span class="stat">Twitter <b id="twspend">—</b></span>
  <span class="stat">heartbeat <b id="hb">—</b></span>
  <span class="stat" id="statebadge"></span>
  <span class="controls" style="margin-left:auto">
    <button onclick="cmd('pause')">Pause</button>
    <button class="approve" title="clears pause AND the kill-switch halt" onclick="cmd('resume')">Resume / clear halt</button>
    <button onclick="cmd('flatten_request')">Flatten</button>
    <button class="halt" onclick="if(confirm('HALT all trading?'))cmd('halt')">HALT</button>
  </span>
</header>
<main>
  <section class="wide">
    <h2>Learning — what the agent has concluded from its own results</h2>
    <div id="learning" class="muted">no resolved history yet</div>
    <div style="margin-top:8px">Settle a market:
      <input id="settle_sym" placeholder="symbol" style="background:#21262d;color:#c9d1d9;border:1px solid #30363d;border-radius:5px;padding:2px 6px">
      <button class="approve" onclick="settle(1)">resolved YES</button>
      <button class="reject" onclick="settle(0)">resolved NO</button></div>
  </section>
  <section class="wide">
    <h2>Strategy — steer which markets the desk looks into</h2>
    <div>Directive (the strategy lead follows this when picking markets):</div>
    <textarea id="directive" rows="2" style="width:100%;background:#21262d;color:#c9d1d9;
      border:1px solid #30363d;border-radius:5px;padding:5px;margin:4px 0"
      oninput="dirDirty=true"
      placeholder="e.g. focus on large-cap crypto with fresh catalysts; avoid memecoins"></textarea>
    <button class="approve" onclick="saveDirective()">save directive</button>
    <span id="dirstatus" class="muted"></span>
    <div style="margin-top:10px">Look into a specific market next cycle:
      <input id="focus_sym" placeholder="symbol e.g. DOGE/USD" style="background:#21262d;color:#c9d1d9;border:1px solid #30363d;border-radius:5px;padding:2px 6px">
      <button class="approve" onclick="addFocus()">add to focus</button>
      <button class="reject" onclick="cmd('clear_focus')">clear focus</button>
      <div style="margin-top:4px">current focus: <span id="focuslist" class="muted">none</span></div>
    </div>
  </section>
  <section class="wide">
    <h2>Agent context — the exact prompt each agent was given
      <select id="agentfilter" onchange="refresh()">
        <option value="">all agents</option><option>strategy</option>
        <option>research</option><option>critic</option><option>execution</option></select></h2>
    <div style="display:flex;gap:12px">
      <div class="log" style="flex:0 0 340px;max-height:300px">
        <table><thead><tr><th>ts</th><th>agent</th><th>symbol</th><th></th></tr></thead>
        <tbody id="agentctx"></tbody></table></div>
      <pre id="ctxview" style="flex:1;margin:0;max-height:300px;overflow:auto;background:#0d1117;
        border:1px solid #30363d;border-radius:6px;padding:8px;white-space:pre-wrap;color:#adbac7">select an agent invocation to view its full context →</pre>
    </div>
  </section>
  <section class="wide">
    <h2>Pending approvals (your decision)</h2>
    <table><thead><tr><th>id</th><th>symbol</th><th>side</th><th>qty</th>
      <th>limit</th><th>notional</th><th>conf</th><th>edge</th><th></th></tr></thead>
      <tbody id="approvals"></tbody></table>
  </section>
  <section class="wide">
    <h2>Decision trail — every action / decision / rejection
      <input id="symfilter" placeholder="filter symbol…" oninput="refresh()"
             style="background:#21262d;color:#c9d1d9;border:1px solid #30363d;border-radius:5px;padding:2px 6px">
      <a href="/api/decisions.csv" style="color:#58a6ff;margin-left:8px">export CSV</a></h2>
    <div class="log"><table><thead><tr><th>id</th><th>ts</th><th>cycle</th>
      <th>stage</th><th>action</th><th>symbol</th><th>reason</th><th>detail</th></tr></thead>
      <tbody id="decisions"></tbody></table></div>
  </section>
  <section class="wide">
    <h2>Event log
      <select id="lvl" onchange="refresh()">
        <option value="">all levels</option><option>info</option>
        <option>warning</option><option>critical</option></select></h2>
    <div class="log"><table><thead><tr><th>id</th><th>ts</th><th>level</th>
      <th>kind</th><th>message</th></tr></thead>
      <tbody id="events"></tbody></table></div>
  </section>
  <section><h2>Open positions</h2>
    <table><thead><tr><th>venue</th><th>symbol</th><th>side</th><th>qty</th>
      <th>avg</th><th>uPnL</th></tr></thead><tbody id="positions"></tbody></table></section>
  <section><h2>Recent trades</h2>
    <table><thead><tr><th>ts</th><th>symbol</th><th>side</th><th>qty</th>
      <th>price</th><th>fee</th></tr></thead><tbody id="trades"></tbody></table></section>
  <section class="wide"><h2>Recent theses — with plain-English "why" (LLM)</h2>
    <table><thead><tr><th>id</th><th>ts</th><th>market</th><th>agent</th>
      <th>prob</th><th>conf</th><th>verdict</th><th>why</th></tr></thead>
      <tbody id="theses"></tbody></table></section>
</main>
<script>
const $ = id => document.getElementById(id);
const esc = s => (s==null?'':String(s)).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function rows(tb, data, cells){ $(tb).innerHTML = data.map(r =>
  '<tr>'+cells(r).map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('') ||
  '<tr><td class="muted">none</td></tr>'; }

async function cmd(kind){
  await fetch('/api/command',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({kind})}); refresh(); }
async function decide(id, decision){
  let reason=null;
  if(decision==='rejected')  // capture WHY so the agents learn what you won't accept
    reason=prompt('Why reject? (optional — helps the bot stop proposing similar trades)')||'';
  await fetch('/api/approval',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({id,decision,reason})}); refresh(); }
let dirDirty=false;
async function saveDirective(){
  const text=$('directive').value;
  await fetch('/api/command',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({kind:'set_strategy',payload:{text}})});
  dirDirty=false; $('dirstatus').textContent=' saved — applies next cycle'; refresh(); }
async function addFocus(){
  const symbol=$('focus_sym').value.trim(); if(!symbol)return;
  await fetch('/api/command',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({kind:'focus_market',payload:{symbol}})});
  $('focus_sym').value=''; refresh(); }
async function viewCtx(id){
  const v=$('ctxview'); v.textContent='loading…';
  const d=await (await fetch('/api/agent_context?id='+id)).json();
  if(d.error){ v.textContent=d.error; return; }
  const hdr='agent: '+d.agent+'   symbol: '+(d.symbol||'-')+'   cycle: '+d.cycle+'   '+d.ts+'\\n'+
            '─'.repeat(60)+'\\n';
  const body=(d.messages||[]).map(m=>'['+m.role.toUpperCase()+']\\n'+m.content).join('\\n\\n'+'─'.repeat(60)+'\\n');
  v.textContent=hdr+body; }
async function settle(outcome){
  const symbol=$('settle_sym').value.trim(); if(!symbol)return;
  await fetch('/api/command',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({kind:'settle',payload:{symbol,outcome}})});
  $('settle_sym').value=''; refresh(); }

async function refresh(){
  const lvl = $('lvl').value, sym = $('symfilter').value.trim();
  const d = await (await fetch('/api/state?level='+encodeURIComponent(lvl)
                   +'&symbol='+encodeURIComponent(sym))).json();
  $('equity').textContent = d.pnl? '$'+(+d.pnl.equity).toFixed(2):'—';
  $('rpnl').textContent   = d.pnl? '$'+(+d.pnl.realized_pnl_day).toFixed(2):'—';
  $('nopen').textContent  = d.positions.length;
  $('spend').textContent  = '$'+(+d.spend.cost_usd).toFixed(5);
  $('twspend').textContent= d.twitter_spend? ('$'+(+d.twitter_spend.cost_usd).toFixed(4)+' / '+d.twitter_spend.reads+' reads'):'—';
  $('hb').textContent     = d.heartbeat || '—';
  $('statebadge').innerHTML = d.halted
    ? '<b class="lvl-critical">⛔ HALTED (kill-switch)</b>'
    : (d.paused ? '<b class="lvl-warning">⏸ paused</b>' : '<b class="lvl-info">● running</b>');

  const m = d.learning;
  if(m && (m.n_resolved||m.n_pnl)){
    const pct=x=>x==null?'—':(100*x).toFixed(0)+'%';
    $('learning').innerHTML =
      'resolved theses <b>'+m.n_resolved+'</b> · Brier <b>'+(m.brier==null?'—':(+m.brier).toFixed(3))+
      '</b> · hit-rate <b>'+pct(m.hit_rate)+'</b> · closed trades <b>'+m.n_pnl+
      '</b> · win-rate <b>'+pct(m.win_rate)+'</b> · realized P&L <b>$'+(+m.total_pnl).toFixed(2)+
      '</b><br>applied feedback: confidence ×<b>'+m.conf_multiplier+'</b>, edge haircut ×<b>'+m.edge_haircut+
      '</b> '+(m.conf_multiplier<1||m.edge_haircut<1?'<span class="lvl-warning">(being more cautious)</span>':'<span class="lvl-info">(neutral)</span>');
  } else { $('learning').textContent='no resolved history yet'; }

  if(!dirDirty && document.activeElement!==$('directive'))
    $('directive').value = d.strategy_directive || '';
  $('focuslist').textContent = (d.strategy_focus && d.strategy_focus.length)
    ? d.strategy_focus.join(', ') : 'none';

  const titles = d.titles || {};
  // readable title for a symbol, with the raw symbol kept as a hover tooltip
  const T = sym => '<span title="'+esc(sym)+'">'+esc(titles[sym]||sym)+'</span>';

  rows('approvals', d.approvals, r=>{const i=r.intent||{};return [r.id,
    T(i.symbol), esc(i.side), i.qty, i.limit_price,
    i.notional!=null?(+i.notional).toFixed(2):'', i.confidence!=null?(+i.confidence).toFixed(2):'',
    i.edge!=null?(+i.edge).toFixed(3):'',
    '<button class="approve" onclick="decide('+r.id+',\\'approved\\')">approve</button> '+
    '<button class="reject" onclick="decide('+r.id+',\\'rejected\\')">reject</button>'];});
  rows('decisions', d.decisions, r=>{
    let det=''; try{det=JSON.stringify(JSON.parse(r.detail_json));}catch(e){det=r.detail_json||'';}
    return [r.id, esc(r.ts), esc(r.cycle), esc(r.stage),
      '<b>'+esc(r.action)+'</b>', r.symbol?T(r.symbol):'', esc(r.reason),
      '<span class="muted" title="'+esc(det)+'">'+esc(det.slice(0,80))+'</span>'];});
  rows('events', d.events, r=>[r.id, esc(r.ts),
    '<span class="lvl-'+r.level+'">'+r.level+'</span>',
    '<span class="kind">'+esc(r.kind)+'</span>', esc(r.message)]);
  const af=$('agentfilter').value;
  const acx=(d.agent_contexts||[]).filter(r=>!af||r.agent===af);
  rows('agentctx', acx, r=>[esc((r.ts||'').slice(11)), '<b>'+esc(r.agent)+'</b>',
    esc(r.symbol||''), '<button class="explain-btn" onclick="viewCtx('+r.id+')">view</button>']);
  rows('positions', d.positions, r=>[esc(r.venue),T(r.symbol),esc(r.side),
    r.qty,(+r.avg_price).toFixed(3),(+r.unrealized_pnl).toFixed(2)]);
  rows('trades', d.trades, r=>[esc(r.executed_at),T(r.symbol),esc(r.side),
    r.qty,(+r.price).toFixed(3),(+r.fee).toFixed(3)]);
  rows('theses', d.theses, r=>[r.id,esc(r.created_at),esc(r.market),esc(r.agent),
    (+r.prob_estimate).toFixed(2),(+r.confidence).toFixed(2),esc(r.critic_verdict),
    whyCell(r, d.llm_available)]);
}

function whyCell(r, llmOk){
  if(r.explanation) return '<span class="why" id="exp-'+r.id+'">'+esc(r.explanation)+'</span>'+
    ' <button class="explain-btn" title="regenerate" onclick="explain('+r.id+',true)">↻</button>';
  if(!llmOk) return '<span class="muted">LLM off</span>';
  return '<button class="explain-btn" id="exp-'+r.id+'" onclick="explain('+r.id+')">explain</button>';
}
async function explain(id, force){
  const el=$('exp-'+id); if(el) el.outerHTML='<span class="why" id="exp-'+id+'">generating…</span>';
  const r=await fetch('/api/explain',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({thesis_id:id, force:!!force})});
  const d=await r.json(); const e=$('exp-'+id);
  if(e) e.textContent = d.summary || d.error || 'failed';
}
refresh(); setInterval(refresh, 3000);
</script>
</body></html>"""


@app.route("/")
def index():
    return PAGE


def _clean_title(symbol: str, market: str) -> str:
    """Human-readable label for a symbol. Alpaca assets -> the asset name
    (e.g. 'Bitcoin (BTC/USD)'); event contracts (Polymarket/Kalshi) -> the
    contract's question/title. Falls back to the raw symbol."""
    m = (market or "").strip()
    if not m:
        return symbol
    if " — direction" in m:           # Alpaca directional asset
        return m.split(" — ")[0].strip() or symbol
    return m                           # event-contract question/title


def _title_map() -> dict:
    """symbol -> human-readable title, sourced from tracked markets."""
    out = {}
    try:
        for t in STORE.tracked_events():
            if t.get("symbol"):
                out[t["symbol"]] = _clean_title(t["symbol"], t.get("market"))
    except Exception:  # noqa: BLE001
        pass
    return out


@app.route("/api/state")
def api_state():
    level = request.args.get("level") or None
    events = STORE.recent_events(limit=200)
    if level:
        events = [e for e in events if e["level"] == level]
    approvals = []
    for a in STORE.pending_approvals():
        try:
            a = {**a, "intent": __import__("json").loads(a["intent_json"])}
        except Exception:  # noqa: BLE001
            a = {**a, "intent": {}}
        approvals.append(a)
    hb = [e for e in events if e["kind"] == "heartbeat"]
    symbol = request.args.get("symbol") or None
    theses = STORE.recent_theses()
    for t in theses:  # attach any already-generated narrative (no LLM call here)
        ex = STORE.get_explanation(t["id"])
        t["explanation"] = ex["text"] if ex else None
    return jsonify({
        "pnl": STORE.latest_pnl(),
        "positions": STORE.open_positions(),
        "trades": STORE.recent_trades(),
        "theses": theses,
        "titles": _title_map(),
        "llm_available": bool(LLM and LLM.available()),
        "halted": bool(STORE.get_state("halted", False)),
        "paused": bool(STORE.get_state("paused", False)),
        "events": events,
        "learning": STORE.get_state("learning"),
        "strategy_directive": STORE.get_state("strategy_directive", "") or "",
        "strategy_focus": STORE.get_state("strategy_focus", []) or [],
        "agent_contexts": STORE.recent_agent_contexts(limit=60),
        "decisions": STORE.recent_decisions(limit=300, symbol=symbol),
        "approvals": approvals,
        "spend": STORE.llm_spend_today(),
        "twitter_spend": STORE.twitter_spend_today(),
        "heartbeat": hb[0]["ts"] if hb else None,
    })


@app.route("/api/decisions.csv")
def api_decisions_csv():
    import csv
    import io
    from flask import Response
    rows = STORE.all_decisions()
    buf = io.StringIO()
    cols = ["id", "ts", "cycle", "stage", "action", "symbol", "thesis_id", "reason", "detail_json"]
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in cols})
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=decision_trail.csv"})


@app.route("/api/explain", methods=["POST"])
def api_explain():
    """Generate (or return cached) a plain-English narrative of a thesis's
    decision, using the LLM on this display server."""
    body = request.get_json(force=True) or {}
    tid = body.get("thesis_id")
    if tid is None:
        return jsonify({"error": "thesis_id required"}), 400
    if LLM is None or not LLM.available():
        return jsonify({"error": "LLM unavailable on dashboard "
                                 "(set OPENROUTER_API_KEY)"}), 503
    try:
        res = explain_thesis(STORE, LLM, int(tid), force=bool(body.get("force")))
    except BudgetExceeded as e:
        return jsonify({"error": f"LLM budget exhausted: {e}"}), 429
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 500
    return jsonify(res)


@app.route("/api/command", methods=["POST"])
def api_command():
    body = request.get_json(force=True) or {}
    kind = body.get("kind")
    if kind not in VALID_COMMANDS:
        return jsonify({"error": f"unknown command {kind!r}"}), 400
    payload = body.get("payload") or {}
    cmd_id = STORE.add_command(kind, payload, requested_by="dashboard")
    STORE.emit_event("info", "command", f"dashboard issued '{kind}' (cmd {cmd_id})")
    return jsonify({"ok": True, "command_id": cmd_id})


@app.route("/api/agent_context")
def api_agent_context():
    """Full prompt/context for one agent invocation (system + user messages)."""
    try:
        ctx_id = int(request.args.get("id", ""))
    except ValueError:
        return jsonify({"error": "id required"}), 400
    ctx = STORE.get_agent_context(ctx_id)
    if not ctx:
        return jsonify({"error": f"no context {ctx_id}"}), 404
    return jsonify(ctx)


@app.route("/api/approval", methods=["POST"])
def api_approval():
    body = request.get_json(force=True) or {}
    aid, decision = body.get("id"), body.get("decision")
    if decision not in ("approved", "rejected"):
        return jsonify({"error": "decision must be approved|rejected"}), 400
    if not STORE.get_approval(aid):
        return jsonify({"error": f"no approval {aid}"}), 404
    reason = (body.get("reason") or "").strip() or None
    STORE.set_approval_status(aid, decision, reason=reason)
    msg = f"dashboard {decision} approval {aid}" + (f": {reason}" if reason else "")
    STORE.emit_event("info", "approval_decision", msg)
    return jsonify({"ok": True})


def main():
    global STORE
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8099)
    args = ap.parse_args()

    global LLM
    s = load_settings()
    STORE = Store(s.db_path)
    STORE.init_db()
    LLM = LLMClient(s, STORE)
    print(f"LLM explanations: {'enabled' if LLM.available() else 'disabled (no OPENROUTER_API_KEY)'}")
    print(f"Dashboard on http://{args.host}:{args.port}  (db={s.db_path})")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
