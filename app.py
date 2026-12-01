"""Audit-AI Pro web application. Run with `python app.py` or `flask --app app run`."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from datetime import date, timedelta

import pandas as pd
from flask import Flask, jsonify, render_template_string, request, send_file

from audit_model import BASE_DIR, DATA_PATH, retrieve_examples, score_frame, train_model

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
MODEL_PATH = BASE_DIR / "audit_model.joblib"
METRICS_PATH = BASE_DIR / "model_metrics.json"


def load_or_train():
    # Always rebuild the tiny demonstration model at launch. This prevents stale
    # or missing pickle files from taking down a fresh deployment.
    bundle, metrics = train_model(DATA_PATH)
    try:
        import joblib
        joblib.dump(bundle, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    except OSError:
        # Some serverless/container deployments use read-only filesystems.
        pass
    return bundle, metrics


MODEL, METRICS = load_or_train()

PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="theme-color" content="#10161b"><title>LedgerLens | Audit Intelligence</title>
<style>
:root{--bg:#10161b;--panel:#171f25;--panel2:#1b262d;--line:#2a3841;--ink:#edf3f1;--muted:#91a19f;--mint:#a6e7c8;--mint2:#4db889;--amber:#f3bd70;--red:#ec877f;--blue:#8bc8df}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(900px 500px at 85% -10%,#24413a 0%,transparent 65%),var(--bg);color:var(--ink);font:15px/1.5 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}button,input,select{font:inherit}button{cursor:pointer}a{color:var(--mint)}.shell{max-width:1260px;margin:auto;padding:28px 26px 70px}.top{display:flex;align-items:center;justify-content:space-between;gap:16px;margin-bottom:32px}.brand{display:flex;gap:12px;align-items:center}.logo{width:42px;height:42px;border-radius:13px;background:#25473a;color:var(--mint);display:grid;place-items:center;font-size:21px}.brand strong{display:block;letter-spacing:.02em}.brand small,.muted{color:var(--muted)}.pill{border:1px solid var(--line);border-radius:999px;padding:7px 12px;color:#bfd1ca;font-size:12px}.hero{display:flex;justify-content:space-between;align-items:end;gap:24px;margin-bottom:24px}.eyebrow{text-transform:uppercase;letter-spacing:.15em;font-size:11px;color:var(--mint);font-weight:700}.hero h1{font-size:clamp(30px,4vw,48px);line-height:1.08;letter-spacing:-.04em;margin:8px 0 10px;max-width:750px}.hero p{color:var(--muted);max-width:670px;margin:0}.heroStat{min-width:190px;border-left:1px solid var(--line);padding-left:24px}.heroStat b{font-size:28px;display:block}.grid{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(280px,.8fr);gap:18px}.panel{background:linear-gradient(160deg,rgba(29,41,47,.96),rgba(21,29,34,.96));border:1px solid var(--line);border-radius:18px;padding:22px;box-shadow:0 14px 50px #0002}.panelHead{display:flex;justify-content:space-between;align-items:start;gap:12px;margin-bottom:18px}.panel h2{font-size:17px;margin:0 0 4px}.panelHead p{margin:0;color:var(--muted);font-size:13px}.tabs{display:flex;gap:7px;background:#11191e;border:1px solid var(--line);padding:5px;border-radius:12px;margin-bottom:19px;width:max-content}.tab{border:0;background:transparent;color:var(--muted);padding:8px 13px;border-radius:8px}.tab.active{background:#2a4439;color:var(--mint)}.formGrid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.field{display:flex;flex-direction:column;gap:7px}.field.full{grid-column:1/-1}.field label{font-size:12px;color:#b8c7c3}.field input{width:100%;background:#11191e;color:var(--ink);border:1px solid #34434a;border-radius:10px;padding:11px 12px;outline:none}.field input:focus{border-color:var(--mint2);box-shadow:0 0 0 3px #4db8891f}.drop{border:1px dashed #526a68;background:#141e22;border-radius:13px;padding:24px;text-align:center;color:var(--muted)}.drop input{max-width:100%;margin-top:11px}.drop b{color:var(--ink)}.btn{border:1px solid #8bd9b5;background:var(--mint);color:#10251c;border-radius:10px;padding:11px 17px;font-weight:700}.btn:hover{background:#baf1d4}.btn.secondary{background:#1e2c31;color:var(--ink);border-color:#3b5055}.actions{display:flex;gap:9px;align-items:center;margin-top:16px}.small{font-size:12px;color:var(--muted)}.sideStack{display:grid;gap:16px}.health{display:flex;align-items:center;gap:10px;color:#cce6d9;font-size:13px}.dot{width:8px;height:8px;background:#70d69e;border-radius:50%;box-shadow:0 0 12px #70d69e}.metric{font-size:28px;font-weight:700;margin:10px 0 0}.metricLabel{font-size:12px;color:var(--muted)}.metrics{display:grid;grid-template-columns:1fr 1fr;gap:16px}.notice{border-left:3px solid var(--amber);padding:11px 13px;background:#342a1e;border-radius:0 10px 10px 0;color:#e7d1ac;font-size:12px}.results{margin-top:18px;display:none}.resultTop{display:flex;justify-content:space-between;align-items:center;gap:14px;margin-bottom:15px}.resultTop h2{margin:0}.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:15px}.kpi{background:#121a1e;border:1px solid var(--line);padding:13px;border-radius:12px}.kpi strong{display:block;font-size:20px}.kpi span{font-size:11px;color:var(--muted)}.bar{height:6px;background:#29363a;border-radius:9px;margin-top:9px;overflow:hidden}.bar i{display:block;height:100%;background:var(--mint2);border-radius:9px}.tableWrap{overflow:auto;max-height:440px;border:1px solid var(--line);border-radius:11px}table{border-collapse:collapse;width:100%;min-width:730px;font-size:12px}th,td{text-align:left;padding:10px 11px;border-bottom:1px solid #28363c;white-space:nowrap}th{position:sticky;top:0;background:#1b272c;color:#afc2bb;font-weight:600}tr:last-child td{border-bottom:0}.score{font-weight:700}.score.high{color:var(--red)}.score.mid{color:var(--amber)}.score.low{color:var(--mint)}.retrieval{display:grid;gap:9px}.match{padding:10px;background:#121a1e;border:1px solid var(--line);border-radius:10px;font-size:12px}.match small{display:block;color:var(--muted);margin-top:4px}.footer{margin-top:24px;color:var(--muted);font-size:11px;display:flex;justify-content:space-between;gap:12px}.error{color:#ffb4ac;margin-top:12px}.busy{opacity:.65;pointer-events:none}@media(max-width:850px){.grid{grid-template-columns:1fr}.hero{align-items:start;flex-direction:column}.heroStat{border-left:0;border-top:1px solid var(--line);padding:12px 0 0}.kpis{grid-template-columns:1fr 1fr}}@media(max-width:540px){.shell{padding:18px 14px 45px}.top{margin-bottom:23px}.formGrid{grid-template-columns:1fr}.field.full{grid-column:auto}.panel{padding:16px}.hero h1{font-size:34px}.kpis{grid-template-columns:1fr 1fr}}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:23px}.chartCard{background:#121a1e;border:1px solid var(--line);border-radius:12px;padding:15px}.chartCard h3{font-size:13px;margin:0 0 14px}.donutRow{display:flex;align-items:center;gap:17px}.donut{width:116px;height:116px;border-radius:50%;display:grid;place-items:center;flex:none}.donut:after{content:attr(data-total);width:77px;height:77px;border-radius:50%;background:#121a1e;display:grid;place-items:center;font-size:19px;font-weight:700}.legend{display:grid;gap:8px;font-size:11px;color:#b5c6c0}.legend span{display:flex;align-items:center;gap:7px}.swatch{width:8px;height:8px;border-radius:50%;display:inline-block}.hbar{display:grid;grid-template-columns:110px 1fr 30px;align-items:center;gap:9px;margin:12px 0;font-size:11px;color:#b5c6c0}.hbarTrack{height:9px;border-radius:8px;background:#29363a;overflow:hidden}.hbarTrack i{height:100%;display:block;border-radius:8px}@media(max-width:620px){.charts{grid-template-columns:1fr}}
</style></head><body><main class="shell">
<header class="top"><div class="brand"><div class="logo">◈</div><div><strong>LedgerLens</strong><small>Audit intelligence workspace</small></div></div><div class="pill">LOCAL DEMO · MODEL READY</div></header>
<section class="hero"><div><div class="eyebrow">Financial review, with context</div><h1>Find the transactions that deserve a closer look.</h1><p>Review the purpose, weekday or weekend timing, amount plausibility, model score, and supporting signals for one transaction or a full ledger.</p></div><div class="heroStat"><b>01 <span style="color:var(--mint)">/</span> Review</b><span class="muted">Assistive risk screening</span></div></section>
<section class="grid"><div class="panel" id="inputPanel"><div class="panelHead"><div><h2>Start an audit</h2><p>Enter a transaction or upload your ledger as CSV.</p></div><span class="pill">CSV up to 12 MB</span></div>
<div class="tabs"><button class="tab active" data-mode="single">Single entry</button><button class="tab" data-mode="bulk">Bulk ledger</button></div>
<form id="singleForm"><div class="formGrid"><div class="field"><label for="amount">Invoice amount (₹)</label><input id="amount" type="number" min="0" step="0.01" value="12450" required></div><div class="field"><label for="date">Invoice date</label><input id="date" type="date" required></div><div class="field full"><label for="party">Vendor / party</label><input id="party" value="Kumar Office Supplies" placeholder="Vendor name"></div><div class="field full"><label for="purpose">Business purpose</label><input id="purpose" value="Monitor for company" placeholder="Why is this expense needed for the business?" required></div><div class="field full"><label for="narration">Invoice narration / description</label><input id="narration" value="" placeholder="Details from the bill"></div></div><div class="actions"><button class="btn" type="submit">Analyze transaction <span>→</span></button><span class="small">Typically under a second</span></div></form>
<form id="bulkForm" style="display:none"><label class="drop" for="file"><b>Choose a ledger CSV</b><br>Use your existing column names. Amount is required; date, vendor and narration add context.<br><input id="file" type="file" accept=".csv,text/csv" required></label><div class="actions"><button class="btn" type="submit">Analyze ledger <span>→</span></button><a class="small" href="/sample.csv">Download sample CSV</a></div></form>
<div id="error" class="error"></div></div>
<aside class="sideStack"><div class="panel"><div class="panelHead"><div><h2>Model status</h2><p>Three models train from labeled CSV data on startup.</p></div></div><div class="health"><i class="dot"></i>Training and inference pipeline ready</div><div class="metrics"><div><div class="metric">{{ metrics.rows }}</div><div class="metricLabel">fraud examples</div></div><div><div class="metric">{{ (metrics.roc_auc * 100)|round|int }}%</div><div class="metricLabel">fraud holdout ROC AUC</div></div><div><div class="metric">{{ metrics.purpose_examples }}</div><div class="metricLabel">purpose / amount examples</div></div><div><div class="metric">{{ (metrics.purpose_holdout_balanced_accuracy * 100)|round|int }}%</div><div class="metricLabel">purpose balanced accuracy ({{ metrics.purpose_holdout_rows }} holdout rows)</div></div><div><div class="metric">{{ (metrics.amount_holdout_balanced_accuracy * 100)|round|int }}%</div><div class="metricLabel">amount balanced accuracy ({{ metrics.amount_holdout_rows }} holdout rows)</div></div></div><div class="small" style="margin-top:15px">Synthetic starter labels. Replace with auditor-reviewed examples for meaningful evaluation.</div></div>
<div class="panel"><div class="panelHead"><div><h2>How to read this</h2><p>Risk scores prioritize human review.</p></div></div><div class="notice">Purpose category and amount plausibility come from trained classifiers. Weekend dates appear as context only; timing is not treated as fraud by itself.</div><p class="small" style="margin:14px 0 0">The models learn from labeled examples in the repository. Similar examples are retrieved from the purpose training data. Review source documents before making a decision.</p></div></aside></section>
<section class="panel" style="margin-top:18px"><div class="panelHead"><div><h2>Tally voucher import</h2><p>Read vouchers from Tally running on this same machine.</p></div></div><div class="formGrid"><div class="field"><label for="tallyFrom">From</label><input id="tallyFrom" type="date"></div><div class="field"><label for="tallyTo">To</label><input id="tallyTo" type="date"></div></div><div class="actions"><button id="tallyImport" class="btn secondary" type="button">Fetch from Tally</button></div><p class="small">Enable TallyPrime HTTP/XML server, usually port 9000. Imported voucher IDs show provenance; original bills still need verification.</p></section>
<section class="panel results" id="results"><div class="resultTop"><div><div class="eyebrow">Review summary</div><h2 id="summaryTitle">Analysis complete</h2></div><button id="download" class="btn secondary" type="button">Export CSV ↓</button></div><div class="kpis" id="kpis"></div><div class="charts"><div class="chartCard"><h3>Review priority distribution</h3><div class="donutRow"><div id="donut" class="donut" data-total="0"></div><div id="legend" class="legend"></div></div></div><div class="chartCard"><h3>Score bands</h3><div id="bandBars"></div></div><div class="chartCard"><h3>Purpose and date signals</h3><div id="purposeBars"></div><div id="dateBars"></div></div></div><div class="panelHead"><div><h2>Transaction results</h2><p>Higher scores indicate a stronger match to patterns in the labeled demo data.</p></div><span class="pill" id="countPill"></span></div><div class="tableWrap"><table><thead id="thead"></thead><tbody id="tbody"></tbody></table></div><div class="panelHead" style="margin:20px 0 10px"><div><h2>Similar demo examples</h2><p>Local retrieval by narration similarity. This is reference context, not evidence.</p></div></div><div class="retrieval" id="retrieval"></div></section>
<footer class="footer"><span>LedgerLens · Local-first audit screening</span><span>Uploads are processed in memory and not retained by the app.</span></footer></main>
<script>
const one=(s)=>document.querySelector(s), tabs=[...document.querySelectorAll('.tab')];let latest=[];
const now=new Date();one('#date').value=new Date(now.getTime()-now.getTimezoneOffset()*60000).toISOString().slice(0,10);one('#tallyTo').value=one('#date').value;one('#tallyFrom').value=new Date(now.getTime()-30*86400000-now.getTimezoneOffset()*60000).toISOString().slice(0,10);
tabs.forEach(t=>t.onclick=()=>{tabs.forEach(x=>x.classList.toggle('active',x===t));let bulk=t.dataset.mode==='bulk';one('#singleForm').style.display=bulk?'none':'block';one('#bulkForm').style.display=bulk?'block':'none';one('#error').textContent='';});
function esc(x){return String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function scoreClass(v){return v>=.65?'high':v>=.35?'mid':'low'}
function show(data){latest=data.rows||[];const n=latest.length,avg=latest.reduce((s,r)=>s+r.Risk_Score,0)/(n||1),high=latest.filter(r=>r.Risk_Level==='Risk').length,flagged=latest.filter(r=>r.Review_Flags&&(!r.Review_Flags.startsWith('No basic')||r.Review_Flags.includes('Possible duplicate'))).length;one('#summaryTitle').textContent=n===1?'Transaction ready for review':`${n.toLocaleString()} transactions analyzed`;one('#countPill').textContent=`${n.toLocaleString()} rows`;
one('#kpis').innerHTML=[[n,'Transactions'],[`${(avg*100).toFixed(1)}%`,'Average risk score'],[high,'Risk'],[flagged,'Rows with review flags']].map(([v,l])=>`<div class="kpi"><strong>${esc(v)}</strong><span>${esc(l)}</span>${l==='Average risk score'?`<div class="bar"><i style="width:${Math.min(100,avg*100)}%"></i></div>`:''}</div>`).join('');
const bands=[{name:'Safe',count:latest.filter(r=>r.Risk_Level==='Safe').length,color:'#70d69e'},{name:'Review',count:latest.filter(r=>r.Risk_Level==='Review').length,color:'#f3bd70'},{name:'Risk',count:high,color:'#ec877f'}];let pos=0,stops=bands.map(b=>{let start=pos;pos+=n?b.count/n*100:0;return `${b.color} ${start}% ${pos}%`});one('#donut').style.background=`conic-gradient(${stops.join(',')})`;one('#donut').dataset.total=n;one('#legend').innerHTML=bands.map(b=>`<span><i class="swatch" style="background:${b.color}"></i>${b.name} <b>${b.count}</b></span>`).join('');one('#bandBars').innerHTML=bands.map(b=>`<div class="hbar"><span>${b.name}</span><div class="hbarTrack"><i style="width:${n?b.count/n*100:0}%;background:${b.color}"></i></div><b>${b.count}</b></div>`).join('');
const purposeGroups=[{name:'Business',count:latest.filter(r=>r.Purpose_Class==='Business').length,color:'#70d69e'},{name:'Personal',count:latest.filter(r=>r.Purpose_Class==='Personal').length,color:'#ec877f'},{name:'Mixed / unclear',count:latest.filter(r=>['Mixed','Unclear'].includes(r.Purpose_Class)).length,color:'#f3bd70'}];one('#purposeBars').innerHTML='<div class="small">Purpose model</div>'+purposeGroups.map(b=>`<div class="hbar"><span>${b.name}</span><div class="hbarTrack"><i style="width:${n?b.count/n*100:0}%;background:${b.color}"></i></div><b>${b.count}</b></div>`).join('');const amountOdd=latest.filter(r=>r.Amount_Check==='Unusual compared with labeled examples').length;one('#purposeBars').innerHTML+=`<div class="small" style="margin-top:12px">Amount model: ${amountOdd} unusual vs labeled examples</div>`;const dateGroups=['Weekday','Weekend','Unknown'].map((name,i)=>({name,count:latest.filter(r=>r.Date_Type===name).length,color:['#8bc8df','#f3bd70','#91a19f'][i]}));one('#dateBars').innerHTML='<div class="small" style="margin-top:14px">Invoice date context</div>'+dateGroups.map(b=>`<div class="hbar"><span>${b.name}</span><div class="hbarTrack"><i style="width:${n?b.count/n*100:0}%;background:${b.color}"></i></div><b>${b.count}</b></div>`).join('');
const cols=[['Total','Amount'],['Date','Date'],['Date_Type','Day type'],['Timing_Score','Timing signal'],['Party','Vendor'],['Purpose','Business purpose'],['Purpose_Class','Purpose model'],['Narration','Narration'],['Model_Score','Fraud model'],['Policy_Score','Purpose model risk'],['Amount_Check_Score','Amount anomaly risk'],['Amount_Confidence','Amount model confidence'],['Amount_Check','Amount finding'],['Risk_Score','Combined review score'],['Risk_Level','Disposition'],['Disposition_Reason','Why'],['Source_System','Source'],['Source_Voucher_ID','Tally voucher ID'],['Source_Trust','Provenance'],['Policy_Reason','Model notes'],['Date_Review','Date context'],['Review_Flags','Review flags']];const scoreCols=['Risk_Score','Model_Score','Policy_Score','Amount_Check_Score','Amount_Confidence','Timing_Score'];one('#thead').innerHTML='<tr>'+cols.map(c=>`<th>${c[1]}</th>`).join('')+'</tr>';one('#tbody').innerHTML=latest.slice(0,1000).map(r=>'<tr>'+cols.map(([k])=>`<td class="${scoreCols.includes(k)?'score '+scoreClass(r[k]):''}">${scoreCols.includes(k)?`${(r[k]*100).toFixed(1)}%`:esc(r[k])}</td>`).join('')+'</tr>').join('');
const refs=data.examples?.flat().slice(0,5)||[];one('#retrieval').innerHTML=refs.length?refs.map(x=>`<div class="match">“${esc(x.narration)}”<small>${esc(x.label)} · similarity ${(x.similarity*100).toFixed(0)}%</small></div>`).join(''):'<div class="small">No similar narration was found in the reference data.</div>';one('#results').style.display='block';one('#results').scrollIntoView({behavior:'smooth',block:'start'});one('#error').textContent='';}
async function analyze(opts){one('#inputPanel').classList.add('busy');one('#error').textContent='Analyzing…';try{let res=await fetch(opts.url||'/api/analyze',{method:'POST',body:opts.body,headers:opts.headers||{}}),data=await res.json();if(!res.ok)throw new Error(data.error||'Analysis failed');show(data)}catch(e){one('#error').textContent=e.message}finally{one('#inputPanel').classList.remove('busy')}}
one('#singleForm').onsubmit=e=>{e.preventDefault();const body={Total:one('#amount').value,Date:one('#date').value,Party:one('#party').value,Purpose:one('#purpose').value,Narration:one('#narration').value};analyze({body:JSON.stringify(body),headers:{'Content-Type':'application/json'}})};
one('#bulkForm').onsubmit=e=>{e.preventDefault();let f=one('#file').files[0];if(!f)return;let body=new FormData();body.append('file',f);analyze({body})};
one('#tallyImport').onclick=()=>analyze({url:'/api/tally/analyze',body:JSON.stringify({from:one('#tallyFrom').value,to:one('#tallyTo').value}),headers:{'Content-Type':'application/json'}});
one('#download').onclick=()=>{if(!latest.length)return;const cols=Object.keys(latest[0]),csv=[cols.join(','),...latest.map(r=>cols.map(k=>'"'+String(r[k]??'').replaceAll('"','""')+'"').join(','))].join('\n'),a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));a.download='ledgerlens_audit_review.csv';a.click();URL.revokeObjectURL(a.href)};
</script></body></html>'''


@app.get("/")
def index():
    return render_template_string(PAGE, metrics=METRICS)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_ready": MODEL is not None,
                    "training_rows": METRICS["rows"]})


@app.get("/sample.csv")
def sample():
    return send_file(BASE_DIR / "client_ledger_demo.csv", as_attachment=True,
                     download_name="audit_sample_ledger.csv", mimetype="text/csv")


@app.post("/api/analyze")
def analyze():
    try:
        if request.is_json:
            frame = pd.DataFrame([request.get_json(force=True)])
        elif "file" in request.files:
            uploaded = request.files["file"]
            if not uploaded.filename.lower().endswith(".csv"):
                return jsonify({"error": "Please upload a CSV file."}), 400
            frame = pd.read_csv(uploaded)
            if frame.empty:
                return jsonify({"error": "The uploaded CSV has no rows."}), 400
            if len(frame) > 20000:
                return jsonify({"error": "Please upload at most 20,000 rows at a time."}), 400
        else:
            return jsonify({"error": "Send transaction fields or a CSV file."}), 400
        frame["Source_System"] = "Unverified single-entry" if request.is_json else "Unverified CSV upload"
        scored = score_frame(frame, MODEL)
        examples = retrieve_examples(scored.head(5), MODEL)
        scored = scored.where(pd.notna(scored), None)
        return jsonify({"rows": json.loads(scored.to_json(orient="records", date_format="iso")),
                        "examples": examples})
    except (ValueError, pd.errors.ParserError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Audit analysis failed")
        return jsonify({"error": f"Could not analyze this ledger: {exc}"}), 500


@app.post("/api/tally/analyze")
def analyze_tally():
    """Fetch Tally vouchers over its local XML gateway and score them."""
    payload = request.get_json(silent=True) or {}
    start = str(payload.get("from", ""))
    end = str(payload.get("to", ""))
    try:
        start_date = date.fromisoformat(start)
        end_date = date.fromisoformat(end)
        if start_date > end_date or (end_date - start_date).days > 366:
            return jsonify({"error": "Choose a valid date range of at most one year."}), 400
        start_tally, end_tally = start_date.strftime("%Y%m%d"), end_date.strftime("%Y%m%d")
        company = os.environ.get("TALLY_COMPANY", "")
        company_xml = (f"<SVCURRENTCOMPANY>{_xml_escape(company)}</SVCURRENTCOMPANY>" if company else "")
        xml = f'''<ENVELOPE><HEADER><VERSION>1</VERSION><TALLYREQUEST>Export</TALLYREQUEST><TYPE>Data</TYPE><ID>Vouchers</ID></HEADER><BODY><DESC><STATICVARIABLES>{company_xml}<SVFROMDATE>{start_tally}</SVFROMDATE><SVTODATE>{end_tally}</SVTODATE><SVEXPORTFORMAT>$$SysName:XML</SVEXPORTFORMAT></STATICVARIABLES><FETCHLIST><FETCH>DATE</FETCH><FETCH>MASTERID</FETCH><FETCH>GUID</FETCH><FETCH>VOUCHERNUMBER</FETCH><FETCH>VOUCHERTYPENAME</FETCH><FETCH>PARTYLEDGERNAME</FETCH><FETCH>NARRATION</FETCH><FETCH>AMOUNT</FETCH></FETCHLIST></DESC></BODY></ENVELOPE>'''
        url = os.environ.get("TALLY_URL", "http://127.0.0.1:9000").rstrip("/")
        if urllib.parse.urlparse(url).hostname not in {"127.0.0.1", "localhost", "::1"}:
            return jsonify({"error": "TALLY_URL must point to this machine (localhost/127.0.0.1)."}), 400
        req = urllib.request.Request(url, data=xml.encode("utf-8"),
                                     headers={"Content-Type": "text/xml; charset=utf-8"}, method="POST")
        with urllib.request.urlopen(req, timeout=8) as response:
            root = ET.fromstring(response.read())
        status = root.findtext("./HEADER/STATUS")
        if status == "0":
            details = root.findtext("./BODY/DATA") or "Tally rejected the export request. Check company and XML server settings."
            return jsonify({"error": details[:400]}), 502
        rows = []
        for voucher in root.findall(".//VOUCHER"):
            def val(name):
                return voucher.findtext(name) or ""
            date_raw = val("DATE")
            if len(date_raw) == 8 and date_raw.isdigit():
                date_raw = f"{date_raw[:4]}-{date_raw[4:6]}-{date_raw[6:8]}"
            amount_raw = val("AMOUNT")
            if not amount_raw:
                entries = voucher.findall(".//ALLLEDGERENTRIES.LIST/AMOUNT") + voucher.findall(".//LEDGERENTRIES.LIST/AMOUNT")
                amount_raw = str(sum(abs(float(x.text or 0)) for x in entries)) if entries else ""
            rows.append({"Date": date_raw, "Total": amount_raw, "Party": val("PARTYLEDGERNAME") or val("VOUCHERTYPENAME"),
                         "Narration": val("NARRATION"), "Purpose": val("NARRATION"),
                         "Source_System": "Tally", "Source_Voucher_ID": val("GUID") or val("MASTERID"),
                         "Voucher_Number": val("VOUCHERNUMBER"), "Voucher_Type": val("VOUCHERTYPENAME")})
        if not rows:
            return jsonify({"error": "Tally connected, but no vouchers were returned for that date range."}), 404
        tally_frame = pd.DataFrame(rows)
        scored = score_frame(tally_frame, MODEL)
        scored = scored.where(pd.notna(scored), None)
        examples = retrieve_examples(scored.head(5), MODEL)
        return jsonify({"rows": json.loads(scored.to_json(orient="records", date_format="iso")), "examples": examples})
    except urllib.error.URLError as exc:
        return jsonify({"error": f"Cannot reach local Tally at {os.environ.get('TALLY_URL', 'http://127.0.0.1:9000')}. Enable TallyPrime HTTP/XML server: {exc.reason}"}), 502
    except (ValueError, ET.ParseError) as exc:
        return jsonify({"error": f"Invalid Tally response or date range: {exc}"}), 400


def _xml_escape(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
