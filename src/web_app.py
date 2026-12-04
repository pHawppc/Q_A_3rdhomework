"""Dependency-light local Q&A page backed by the hybrid report index."""
import json
import os
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from hybrid_index import load_index, search_records


ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = Path(os.environ.get("REPORT_INDEX_DIR", ROOT / "work/index"))
LOG_PATH = ROOT / "work/query_log.jsonl"
PORT = int(os.environ.get("PORT", "8765"))

PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>半年报问答知识库</title><style>
:root{--ink:#15243a;--muted:#65758b;--line:#dfe6ef;--blue:#2458d3;--bg:#f3f6fb;--paper:#fff;--gold:#fff7e5}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
.wrap{max-width:1050px;margin:44px auto;padding:0 24px}.hero{margin-bottom:24px}.eyebrow{color:var(--blue);font-size:12px;font-weight:700;letter-spacing:.12em;text-transform:uppercase}
h1{font-size:32px;line-height:1.2;margin:8px 0}.sub{color:var(--muted);margin:0}.panel{background:var(--paper);border:1px solid var(--line);border-radius:16px;padding:22px;box-shadow:0 8px 30px #233c6410}
label{font-weight:650;display:block;margin:0 0 8px}textarea{width:100%;min-height:92px;border:1px solid #cbd5e3;border-radius:10px;padding:13px;font:inherit;resize:vertical;outline-color:var(--blue)}
.row{display:flex;align-items:center;justify-content:space-between;gap:16px;margin-top:13px}.check{display:flex;align-items:center;gap:8px;color:#40516b;font-size:14px}.check input{width:16px;height:16px}
button{background:var(--blue);border:0;color:white;border-radius:9px;padding:10px 20px;font:inherit;font-weight:650;cursor:pointer}button:disabled{opacity:.5;cursor:wait}
.status{color:var(--muted);font-size:13px;margin-top:12px}.answer{margin-top:22px;background:var(--gold);border:1px solid #f0dfb6;border-radius:12px;padding:16px 18px;white-space:pre-wrap}
.answer h2,.hits-title{font-size:18px;margin:0 0 8px}.hits{margin-top:22px}.hit{background:var(--paper);border:1px solid var(--line);border-radius:12px;margin:10px 0;overflow:hidden}.hit summary{cursor:pointer;padding:13px 16px;font-weight:650}.meta{padding:0 16px 8px;color:var(--muted);font-size:12px}.text{padding:0 16px 16px;white-space:pre-wrap;font:13px/1.65 ui-monospace,SFMono-Regular,Menlo,monospace;overflow-wrap:anywhere}
.badge{display:inline-block;background:#edf2ff;color:#274da5;border-radius:999px;padding:2px 9px;font-size:11px;margin-left:8px}.foot{color:var(--muted);font-size:12px;margin-top:20px}
@media(max-width:620px){.wrap{margin:24px auto;padding:0 14px}h1{font-size:26px}.row{align-items:flex-start;flex-direction:column}}
</style></head><body><main class="wrap"><header class="hero"><div class="eyebrow">Annual report evidence search</div><h1>上市公司半年报问答</h1><p class="sub">14 家公司 · Qwen3-Embedding 向量检索 + BM25 关键词检索 · 回答附报告出处</p></header>
<section class="panel"><label for="question">你想查询什么？</label><textarea id="question" placeholder="例如：特变电工 2026 年上半年研发费用是多少？"></textarea>
<div class="row"><label class="check"><input type="checkbox" id="panorama">跨公司全景题：逐家公司召回证据</label><button id="ask">检索并回答</button></div><div class="status" id="status">答案以报告原文证据为依据；可展开每条出处核对页码和内容。</div></section>
<section id="answer"></section><section class="hits" id="hits"></section><p class="foot">提示：本地页面默认展示最相关的原文证据，不会把 Embedding 向量模型误当成答案生成模型。PDF 页码按文件阅读器页码标注。</p></main>
<script>
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const btn=document.querySelector('#ask'), status=document.querySelector('#status');
btn.addEventListener('click',async()=>{const question=document.querySelector('#question').value.trim();if(!question)return;btn.disabled=true;status.textContent='正在进行混合检索…';document.querySelector('#answer').innerHTML='';document.querySelector('#hits').innerHTML='';try{const res=await fetch('/api/search',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question,panorama:document.querySelector('#panorama').checked})});const d=await res.json();if(!res.ok)throw new Error(d.error||'检索失败');if(!d.results.length){status.textContent='没有召回相关内容。可加入公司名称、报告期或指标关键词后重试。';return;}const top=d.results[0];document.querySelector('#answer').innerHTML=`<div class="answer"><h2>答案参考 <span class="badge">原文证据</span></h2><div>${esc(top.text)}</div><p><b>出处：</b>${esc(top.company)}｜${esc(top.section)}｜PDF 第 ${esc(top.pdf_page)} 页｜${esc(top.report_file)}</p></div>`;
document.querySelector('#hits').innerHTML=`<h2 class="hits-title">召回证据（${d.results.length} 条）</h2>`+d.results.map((r,i)=>`<details class="hit" ${i===0?'open':''}><summary>[${i+1}] ${esc(r.company)}｜${esc(r.section)}｜PDF 第 ${esc(r.pdf_page)} 页</summary><div class="meta">${esc(r.report_file)} · 向量分 ${r.dense_score.toFixed(3)} · BM25 ${r.bm25_score.toFixed(3)} · 融合分 ${r.fusion_score.toFixed(4)} · 块 ID ${esc(r.id)}</div><div class="text">${esc(r.text)}</div></details>`).join('');status.textContent=`完成。查询和召回块已记录到 work/query_log.jsonl；${d.panorama?'按公司逐一召回':'全库混合召回'}。`;}catch(e){status.textContent='出错：'+e.message;}finally{btn.disabled=false;}});
</script></body></html>"""


def main():
    if not (INDEX_DIR / "config.json").exists():
        raise SystemExit(f"找不到索引目录：{INDEX_DIR}。先运行 README 中的建索引命令。")
    print("Loading hybrid index and Qwen model…")
    chunks, token_rows, vectors, model = load_index(INDEX_DIR)
    print(f"Loaded {len(chunks)} searchable chunks")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ("/", "/index.html"):
                self.send_error(404)
                return
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/api/search":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length))
                question = str(payload.get("question", "")).strip()
                if not question:
                    raise ValueError("请输入问题")
                panorama = bool(payload.get("panorama"))
                if panorama:
                    results = []
                    for ticker in sorted({r.get("ticker") for r in chunks if r.get("ticker")}):
                        results.extend(search_records(question, chunks, token_rows, vectors, model,
                                                      candidates=20, top_k=1, company_ticker=ticker))
                else:
                    results = search_records(question, chunks, token_rows, vectors, model,
                                             candidates=50, top_k=8)
                LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
                with LOG_PATH.open("a", encoding="utf-8") as log:
                    log.write(json.dumps({"timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                                          "question": question, "mode": "evidence_only",
                                          "panorama_per_company": panorama, "retrieved": results}, ensure_ascii=False) + "\n")
                body = json.dumps({"results": results, "panorama": panorama}, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:
                body = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, fmt, *args):
            print(f"[{self.log_date_time_string()}] {fmt % args}")

    server = HTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Open http://127.0.0.1:{PORT} in your browser")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping local Q&A server")
        server.server_close()


if __name__ == "__main__":
    main()
