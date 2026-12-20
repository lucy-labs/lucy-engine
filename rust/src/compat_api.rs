//! Shared Web Chat Playground UI + Anthropic `/v1/messages` + Ollama `/api/*` compatibility layer.
//! Zero external dependencies; bridges Anthropic and Ollama requests cleanly onto Lucy's OpenAI pipeline
//! (including multimodal image attachments, reasoning/thinking blocks, and SSE / NDJSON streaming).

use std::io::Write;
use std::net::TcpStream;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::serve_http::{json_escape, JsonParser, JsonVal};

/// Returns true when the HTTP `Accept` header indicates a browser requesting HTML.
pub fn wants_html(accept_header: Option<&str>) -> bool {
    let Some(v) = accept_header else { return false; };
    for part in v.split(',') {
        let mut it = part.split(';');
        let media = it.next().unwrap_or("").trim();
        if !media.eq_ignore_ascii_case("text/html") {
            continue;
        }
        let mut q = 1.0f32;
        for param in it {
            let p = param.trim();
            if let Some(rest) = p.strip_prefix("q=").or_else(|| p.strip_prefix("Q=")) {
                if let Ok(val) = rest.trim().parse::<f32>() {
                    q = val;
                }
            }
        }
        if q > 0.0 {
            return true;
        }
    }
    false
}

pub fn write_html_resp(stream: &mut TcpStream, html: &str) -> std::io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
        html.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(html.as_bytes())?;
    stream.flush()
}

pub fn write_json_ok(stream: &mut TcpStream, body: &str) -> std::io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

pub fn write_cors_preflight(stream: &mut TcpStream) -> std::io::Result<()> {
    let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, X-Session-ID, X-Lucy-Priority, X-Lucy-Session, X-Lucy-Thinking-Budget, X-Lucy-Reasoning-Effort, X-Lucy-Allow-Cross-Model-Fallback\r\nConnection: close\r\n\r\n";
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

/// Built-in zero-dependency dark Web Chat Playground (`GET /` in browser or `GET /ui`).
pub const PLAYGROUND_HTML: &str = r##"<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Lucy Engine v1.5.5 Playground</title>
<style>
:root{--bg:#0d1117;--panel:#161b22;--border:#30363d;--text:#e6edf3;--muted:#8b949e;--accent:#58a6ff;--green:#3fb950;--amber:#d29922;--user:#1f3a5f;--bot:#1b222c;}
*{box-sizing:border-box;margin:0;padding:0;}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,'Noto Sans KR',sans-serif;background:var(--bg);color:var(--text);height:100vh;display:flex;flex-direction:column;}
header{display:flex;align-items:center;justify-content:space-between;padding:10px 16px;background:var(--panel);border-bottom:1px solid var(--border);gap:12px;flex-wrap:wrap;}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:15px;}
.badge{font-size:11px;padding:3px 8px;border-radius:999px;background:#1f2937;border:1px solid var(--border);color:var(--muted);}
.badge.ok{color:var(--green);border-color:#238636;}
.badge.vis{color:var(--accent);border-color:#1f6feb;}
.controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap;font-size:12px;color:var(--muted);}
.controls label{display:flex;align-items:center;gap:4px;}
.controls input[type=number],.controls select{background:#0d1117;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:3px 6px;width:68px;font-size:12px;}
.controls button{background:#21262d;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:4px 10px;cursor:pointer;font-size:12px;}
.controls button:hover{border-color:var(--accent);}
#chat{flex:1;overflow-y:auto;padding:18px;display:flex;flex-direction:column;gap:14px;max-width:980px;width:100%;margin:0 auto;}
.msg{max-width:86%;padding:12px 15px;border-radius:12px;line-height:1.58;font-size:14px;white-space:pre-wrap;word-break:break-word;}
.msg.user{align-self:flex-end;background:var(--user);border:1px solid #2b507e;}
.msg.assistant{align-self:flex-start;background:var(--bot);border:1px solid var(--border);}
.msg-imgs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px;}
.msg-imgs img{max-height:160px;max-width:220px;border-radius:8px;border:1px solid var(--border);object-fit:contain;background:#000;}
details.think{margin-bottom:8px;background:#11161d;border:1px solid var(--border);border-radius:8px;padding:6px 10px;font-size:12.5px;color:var(--muted);}
details.think summary{cursor:pointer;color:var(--amber);font-weight:600;user-select:none;}
.meta{margin-top:8px;font-size:11px;color:var(--muted);display:flex;gap:12px;}
.composer-wrap{background:var(--panel);border-top:1px solid var(--border);padding:12px 16px;}
.composer{max-width:980px;margin:0 auto;display:flex;flex-direction:column;gap:8px;}
#previews{display:flex;gap:8px;flex-wrap:wrap;}
.thumb{position:relative;display:inline-block;}
.thumb img{height:64px;border-radius:6px;border:1px solid var(--border);}
.thumb button{position:absolute;top:-6px;right:-6px;width:18px;height:18px;border-radius:50%;border:none;background:#da3633;color:#fff;font-size:11px;cursor:pointer;line-height:18px;}
.row{display:flex;gap:8px;align-items:flex-end;}
textarea{flex:1;background:#0d1117;color:var(--text);border:1px solid var(--border);border-radius:10px;padding:10px 12px;font-size:14px;resize:none;min-height:46px;max-height:180px;font-family:inherit;outline:none;}
textarea:focus{border-color:var(--accent);}
.btn{background:#238636;color:#fff;border:none;border-radius:8px;padding:10px 16px;font-weight:600;cursor:pointer;font-size:13px;height:44px;}
.btn.sec{background:#21262d;border:1px solid var(--border);color:var(--text);padding:10px 12px;}
.btn.stop{background:#da3633;}
.btn:disabled{opacity:.5;cursor:not-allowed;}
.drop-active{outline:2px dashed var(--accent);outline-offset:-4px;}
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>Lucy Engine v1.5.5</span>
    <span id="b-model" class="badge">연결 중...</span>
    <span id="b-vis" class="badge" style="display:none">Vision</span>
    <span id="b-spec" class="badge" style="display:none"></span>
    <span id="b-slots" class="badge"></span>
  </div>
  <div class="controls">
    <label>T<input id="p-temp" type="number" step="0.1" min="0" max="2" value="0.7"/></label>
    <label>top_p<input id="p-topp" type="number" step="0.05" min="0.05" max="1" value="0.95"/></label>
    <label>top_k<input id="p-topk" type="number" step="1" min="0" max="256" value="0"/></label>
    <label>max<input id="p-max" type="number" step="64" min="16" max="8192" value="1024"/></label>
    <label><input id="p-think" type="checkbox" checked/>Think</label>
    <button onclick="clearChat()">초기화</button>
  </div>
</header>
<div id="chat"></div>
<div class="composer-wrap">
  <div class="composer">
    <div id="previews"></div>
    <div class="row">
      <input id="file-in" type="file" accept="image/*" multiple style="display:none"/>
      <button class="btn sec" onclick="document.getElementById('file-in').click()" title="이미지 첨부 (드래그&드롭 / Ctrl+V 가능)">이미지</button>
      <textarea id="prompt" rows="1" placeholder="메시지를 입력하세요 (이미지 드래그·붙여넣기 지원, Enter 전송 / Shift+Enter 줄바꿈)"></textarea>
      <button id="send-btn" class="btn" onclick="sendMsg()">전송</button>
    </div>
  </div>
</div>
<script>
let modelId='lucy', history=[], pendingImgs=[], abortCtrl=null;
const chat=document.getElementById('chat'), promptEl=document.getElementById('prompt'), sendBtn=document.getElementById('send-btn');
async function refreshHealth(){
  try{
    const r=await fetch('/health'); const h=await r.json();
    modelId=h.model||modelId;
    const bm=document.getElementById('b-model'); bm.textContent=modelId; bm.className='badge ok';
    const bs=document.getElementById('b-slots'); bs.textContent=`slots ${h.active_slots||0}/${h.max_slots||1} · max_seq ${h.max_seq||0}`;
    if(h.vision){ const bv=document.getElementById('b-vis'); bv.style.display=''; bv.className='badge vis'; bv.textContent=`Vision (${h.vision_mode||'on'})`; }
    const sp=document.getElementById('b-spec');
    if(h.dflash2){ sp.style.display=''; sp.textContent='DFlash-2'; sp.className='badge ok'; }
    else if(h.mtp_enabled){ sp.style.display=''; sp.textContent='MTP-3'; sp.className='badge ok'; }
  }catch(e){}
}
refreshHealth(); setInterval(refreshHealth, 8000);
function addImageFiles(files){
  for(const f of files){
    if(!f.type.startsWith('image/')) continue;
    const rd=new FileReader();
    rd.onload=()=>{ pendingImgs.push(rd.result); renderPreviews(); };
    rd.readAsDataURL(f);
  }
}
function renderPreviews(){
  const p=document.getElementById('previews'); p.innerHTML='';
  pendingImgs.forEach((url,i)=>{
    const d=document.createElement('div'); d.className='thumb';
    const im=document.createElement('img'); im.src=url;
    const b=document.createElement('button'); b.type='button'; b.textContent='×';
    b.addEventListener('click',()=>{ pendingImgs.splice(i,1); renderPreviews(); });
    d.appendChild(im); d.appendChild(b); p.appendChild(d);
  });
}
document.getElementById('file-in').addEventListener('change',e=>{ addImageFiles(e.target.files); e.target.value=''; });
document.addEventListener('paste',e=>{ if(e.clipboardData&&e.clipboardData.files.length) addImageFiles(e.clipboardData.files); });
document.body.addEventListener('dragover',e=>{ e.preventDefault(); document.body.classList.add('drop-active'); });
document.body.addEventListener('dragleave',()=>document.body.classList.remove('drop-active'));
document.body.addEventListener('drop',e=>{ e.preventDefault(); document.body.classList.remove('drop-active'); if(e.dataTransfer.files.length) addImageFiles(e.dataTransfer.files); });
promptEl.addEventListener('keydown',e=>{ if(e.key==='Enter'&&!e.shiftKey){ e.preventDefault(); sendMsg(); } });
function clearChat(){ if(abortCtrl) abortCtrl.abort(); history=[]; pendingImgs=[]; renderPreviews(); chat.innerHTML=''; }
function appendUserEl(text,imgs){
  const d=document.createElement('div'); d.className='msg user';
  if(imgs.length){ const g=document.createElement('div'); g.className='msg-imgs'; imgs.forEach(u=>{ const im=document.createElement('img'); im.src=u; g.appendChild(im); }); d.appendChild(g); }
  const s=document.createElement('div'); s.textContent=text; d.appendChild(s); chat.appendChild(d); chat.scrollTop=chat.scrollHeight;
}
async function sendMsg(){
  if(abortCtrl){ abortCtrl.abort(); abortCtrl=null; return; }
  const text=promptEl.value.trim(); const imgs=pendingImgs.slice();
  if(!text&&!imgs.length) return;
  promptEl.value=''; pendingImgs=[]; renderPreviews();
  appendUserEl(text,imgs);
  const content=imgs.length ? [...imgs.map(u=>({type:'image_url',image_url:{url:u}})), ...(text?[{type:'text',text}]:[])] : text;
  history.push({role:'user',content});
  const bot=document.createElement('div'); bot.className='msg assistant';
  const det=document.createElement('details'); det.className='think'; det.style.display='none';
  const sum=document.createElement('summary'); sum.textContent='생각 과정 (Thinking)';
  const thinkPre=document.createElement('div'); thinkPre.style.marginTop='6px';
  det.appendChild(sum); det.appendChild(thinkPre); bot.appendChild(det);
  const outDiv=document.createElement('div'); bot.appendChild(outDiv);
  const meta=document.createElement('div'); meta.className='meta'; bot.appendChild(meta);
  chat.appendChild(bot); chat.scrollTop=chat.scrollHeight;
  abortCtrl=new AbortController(); sendBtn.textContent='중지'; sendBtn.className='btn stop';
  const t0=performance.now(); let tFirst=null, rTxt='', cTxt='', cToks=0;
  try{
    const body={
      model:modelId, messages:history, stream:true,
      temperature:parseFloat(document.getElementById('p-temp').value)||0,
      top_p:parseFloat(document.getElementById('p-topp').value)||0.95,
      top_k:parseInt(document.getElementById('p-topk').value)||0,
      max_tokens:parseInt(document.getElementById('p-max').value)||1024,
      chat_template_kwargs:{enable_thinking:document.getElementById('p-think').checked}
    };
    const resp=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal:abortCtrl.signal});
    if(!resp.ok){ history.pop(); outDiv.textContent='HTTP '+resp.status+': '+(await resp.text()); return; }
    const rd=resp.body.getReader(), dec=new TextDecoder(); let buf='', sawDone=false;
    while(true){
      const {value,done}=await rd.read(); if(done) break;
      buf+=dec.decode(value,{stream:true});
      const lines=buf.split('\n'); buf=lines.pop();
      for(const line of lines){
        if(!line.startsWith('data:')) continue;
        const raw=line.slice(5).trim();
        if(!raw) continue;
        if(raw==='[DONE]'){ sawDone=true; continue; }
        let j; try{ j=JSON.parse(raw); }catch{ continue; }
        if(j.error){ throw new Error(j.error.message||JSON.stringify(j.error)); }
        if(j.usage&&j.usage.completion_tokens) cToks=j.usage.completion_tokens;
        const d=(j.choices&&j.choices[0]&&j.choices[0].delta)||{};
        if(d.reasoning_content){ if(tFirst===null) tFirst=performance.now(); det.style.display=''; rTxt+=d.reasoning_content; thinkPre.textContent=rTxt; cToks++; }
        if(d.content){ if(tFirst===null) tFirst=performance.now(); cTxt+=d.content; outDiv.textContent=cTxt; cToks++; }
        chat.scrollTop=chat.scrollHeight;
      }
    }
    const dt=(performance.now()-t0)/1000, ttft=tFirst?((tFirst-t0)/1000):dt;
    const tps=cToks>0&&dt>0?(cToks/dt).toFixed(1):'0.0';
    meta.textContent=`TTFT ${ttft.toFixed(2)}s · ${tps} tok/s · ${cToks} tok · ${dt.toFixed(2)}s`;
    if(sawDone || cTxt.length>0) history.push({role:'assistant',content:cTxt});
    else history.pop();
  }catch(e){
    history.pop();
    if(e.name!=='AbortError') outDiv.textContent='오류: '+e.message;
  }finally{
    abortCtrl=null; sendBtn.textContent='전송'; sendBtn.className='btn'; refreshHealth();
  }
}
</script>
</body>
</html>
"##;

// ---------------------------------------------------------------------------
// Helpers for rebuilding clean OpenAI Chat Completions JSON
// ---------------------------------------------------------------------------

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    out.push_str(&json_escape(s));
    out.push('"');
}

fn push_openai_content_parts(out: &mut String, text_parts: &[String], img_urls: &[String]) {
    if img_urls.is_empty() {
        push_json_str(out, &text_parts.join(""));
        return;
    }
    out.push('[');
    let mut first = true;
    for u in img_urls {
        if !first { out.push(','); }
        first = false;
        out.push_str("{\"type\":\"image_url\",\"image_url\":{\"url\":");
        push_json_str(out, u);
        out.push_str("}}");
    }
    let joined = text_parts.join("");
    if !joined.is_empty() {
        if !first { out.push(','); }
        out.push_str("{\"type\":\"text\",\"text\":");
        push_json_str(out, &joined);
        out.push('}');
    }
    out.push(']');
}

/// Convert Anthropic `POST /v1/messages` JSON body to an OpenAI `/v1/chat/completions` JSON body.
/// Returns `(openai_json, requested_model, stream)`.
pub fn anthropic_to_openai_json(body: &str, default_model: &str) -> Result<(String, String, bool), String> {
    let mut p = JsonParser { s: body.as_bytes(), i: 0 };
    let root = p.parse_val().map_err(|e| format!("Anthropic JSON 오류: {}", e))?;
    let model = root.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or(default_model).to_string();
    let stream = root.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let max_tokens = root.get("max_tokens").and_then(|v| v.as_usize()).unwrap_or(1024).clamp(1, 32768);

    let mut out = String::with_capacity(body.len() + 256);
    out.push_str("{\"model\":");
    push_json_str(&mut out, &model);
    out.push_str(&format!(",\"max_tokens\":{},\"stream\":{}", max_tokens, stream));

    if let Some(t) = root.get("temperature").and_then(|v| v.as_f32()) {
        if t.is_finite() && t >= 0.0 { out.push_str(&format!(",\"temperature\":{}", t)); }
    }
    if let Some(tp) = root.get("top_p").and_then(|v| v.as_f32()) {
        if tp.is_finite() && tp > 0.0 { out.push_str(&format!(",\"top_p\":{}", tp)); }
    }
    if let Some(tk) = root.get("top_k").and_then(|v| v.as_usize()) {
        out.push_str(&format!(",\"top_k\":{}", tk));
    }
    if let Some(JsonVal::Arr(stops)) = root.get("stop_sequences") {
        out.push_str(",\"stop\":[");
        let mut first = true;
        for s in stops {
            if let Some(st) = s.as_str() {
                if !first { out.push(','); }
                first = false;
                push_json_str(&mut out, st);
            }
        }
        out.push(']');
    }
    if let Some(th) = root.get("thinking") {
        if let Some(ty) = th.get("type").and_then(|v| v.as_str()) {
            let en = !ty.eq_ignore_ascii_case("disabled");
            out.push_str(&format!(",\"chat_template_kwargs\":{{\"enable_thinking\":{}}}", en));
            if !en {
                out.push_str(",\"thinking_token_budget\":0");
            } else if let Some(bt) = th.get("budget_tokens").and_then(|v| match v { JsonVal::Num(x) => Some(*x as i64), _ => None }) {
                if bt >= 0 {
                    out.push_str(&format!(",\"thinking_token_budget\":{}", bt));
                }
            }
        }
    }

    out.push_str(",\"messages\":[");
    let mut first_msg = true;
    if let Some(sys) = root.get("system") {
        let sys_txt = match sys {
            JsonVal::Str(s) => s.clone(),
            JsonVal::Arr(arr) => arr.iter().filter_map(|x| x.get("text").and_then(|v| v.as_str())).collect::<Vec<_>>().join("\n"),
            _ => String::new(),
        };
        if !sys_txt.is_empty() {
            out.push_str("{\"role\":\"system\",\"content\":");
            push_json_str(&mut out, &sys_txt);
            out.push('}');
            first_msg = false;
        }
    }
    let msgs = match root.get("messages") {
        Some(JsonVal::Arr(a)) if !a.is_empty() => a,
        _ => return Err("Anthropic messages 배열이 비어 있습니다".into()),
    };
    for m in msgs {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        if !first_msg { out.push(','); }
        first_msg = false;
        out.push_str("{\"role\":");
        push_json_str(&mut out, role);
        out.push_str(",\"content\":");
        match m.get("content") {
            Some(JsonVal::Str(s)) => push_json_str(&mut out, s),
            Some(JsonVal::Arr(blocks)) => {
                out.push('[');
                let mut fb = true;
                for b in blocks {
                    let bt = b.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    if bt == "text" {
                        if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                            if !fb { out.push(','); }
                            fb = false;
                            out.push_str("{\"type\":\"text\",\"text\":");
                            push_json_str(&mut out, t);
                            out.push('}');
                        }
                    } else if bt == "image" {
                        if let Some(src) = b.get("source") {
                            let st = src.get("type").and_then(|v| v.as_str()).unwrap_or("base64");
                            let url_opt = if st == "url" {
                                src.get("url").and_then(|v| v.as_str()).map(|s| s.to_string())
                            } else {
                                let mt = src.get("media_type").and_then(|v| v.as_str()).unwrap_or("image/png");
                                src.get("data").and_then(|v| v.as_str()).map(|d| format!("data:{};base64,{}", mt, d))
                            };
                            if let Some(u) = url_opt {
                                if !fb { out.push(','); }
                                fb = false;
                                out.push_str("{\"type\":\"image_url\",\"image_url\":{\"url\":");
                                push_json_str(&mut out, &u);
                                out.push_str("}}");
                            }
                        }
                    }
                }
                out.push(']');
            }
            _ => out.push_str("\"\""),
        }
        out.push('}');
    }
    out.push_str("]}");
    Ok((out, model, stream))
}

/// Convert Ollama `POST /api/chat` or `POST /api/generate` JSON body into OpenAI `/v1/chat/completions` JSON.
/// Returns `(openai_json, model, stream, is_generate)`.
pub fn ollama_to_openai_json(body: &str, default_model: &str, is_generate: bool) -> Result<(String, String, bool), String> {
    let mut p = JsonParser { s: body.as_bytes(), i: 0 };
    let root = p.parse_val().map_err(|e| format!("Ollama JSON 오류: {}", e))?;
    let model = root.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or(default_model).to_string();
    // Ollama defaults `stream` to true when omitted
    let stream = root.get("stream").and_then(|v| v.as_bool()).unwrap_or(true);

    let opts = root.get("options");
    let max_tokens = match opts.and_then(|o| o.get("num_predict")).and_then(|v| match v { JsonVal::Num(x) => Some(*x as i64), _ => None }) {
        Some(n) if n <= 0 => 4096usize,
        Some(n) => (n as usize).clamp(1, 32768),
        None => 1024usize,
    };
    let mut out = String::with_capacity(body.len() + 256);
    out.push_str("{\"model\":");
    push_json_str(&mut out, &model);
    out.push_str(&format!(",\"max_tokens\":{},\"stream\":{}", max_tokens, stream));

    if let Some(o) = opts {
        if let Some(t) = o.get("temperature").and_then(|v| v.as_f32()) {
            if t.is_finite() && t >= 0.0 { out.push_str(&format!(",\"temperature\":{}", t)); }
        }
        if let Some(tp) = o.get("top_p").and_then(|v| v.as_f32()) {
            if tp.is_finite() && tp > 0.0 { out.push_str(&format!(",\"top_p\":{}", tp)); }
        }
        if let Some(tk) = o.get("top_k").and_then(|v| v.as_usize()) {
            out.push_str(&format!(",\"top_k\":{}", tk));
        }
        if let Some(mp) = o.get("min_p").and_then(|v| v.as_f32()) {
            if mp.is_finite() && mp >= 0.0 && mp <= 1.0 { out.push_str(&format!(",\"min_p\":{}", mp)); }
        }
        if let Some(sd) = o.get("seed").and_then(|v| v.as_usize()) {
            out.push_str(&format!(",\"seed\":{}", sd));
        }
        if let Some(JsonVal::Arr(stops)) = o.get("stop") {
            out.push_str(",\"stop\":[");
            let mut f = true;
            for s in stops {
                if let Some(st) = s.as_str() {
                    if !f { out.push(','); }
                    f = false;
                    push_json_str(&mut out, st);
                }
            }
            out.push(']');
        }
    }
    if let Some(th) = root.get("think").and_then(|v| v.as_bool()) {
        out.push_str(&format!(",\"chat_template_kwargs\":{{\"enable_thinking\":{}}}", th));
    }

    out.push_str(",\"messages\":[");
    let mut first_msg = true;
    if is_generate {
        if let Some(sys) = root.get("system").and_then(|v| v.as_str()) {
            if !sys.is_empty() {
                out.push_str("{\"role\":\"system\",\"content\":");
                push_json_str(&mut out, sys);
                out.push('}');
                first_msg = false;
            }
        }
        let prompt = root.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
        let mut imgs = Vec::new();
        if let Some(JsonVal::Arr(arr)) = root.get("images") {
            for im in arr {
                if let Some(s) = im.as_str() {
                    imgs.push(normalize_ollama_image(s));
                }
            }
        }
        if !first_msg { out.push(','); }
        out.push_str("{\"role\":\"user\",\"content\":");
        push_openai_content_parts(&mut out, &[prompt.to_string()], &imgs);
        out.push('}');
    } else {
        let msgs = match root.get("messages") {
            Some(JsonVal::Arr(a)) if !a.is_empty() => a,
            _ => return Err("Ollama messages 배열이 비어 있습니다".into()),
        };
        for m in msgs {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("");
            let mut imgs = Vec::new();
            if let Some(JsonVal::Arr(arr)) = m.get("images") {
                for im in arr {
                    if let Some(s) = im.as_str() {
                        imgs.push(normalize_ollama_image(s));
                    }
                }
            }
            if !first_msg { out.push(','); }
            first_msg = false;
            out.push_str("{\"role\":");
            push_json_str(&mut out, role);
            out.push_str(",\"content\":");
            push_openai_content_parts(&mut out, &[content.to_string()], &imgs);
            out.push('}');
        }
    }
    out.push_str("]}");
    Ok((out, model, stream))
}

fn normalize_ollama_image(s: &str) -> String {
    let t = s.trim();
    if t.starts_with("data:") || t.starts_with("http://") || t.starts_with("https://") || t.starts_with("file://") {
        t.to_string()
    } else {
        format!("data:image/png;base64,{}", t)
    }
}

// ---------------------------------------------------------------------------
// Ollama metadata endpoints
// ---------------------------------------------------------------------------

pub fn ollama_version_json() -> &'static str {
    "{\"version\":\"0.6.8-lucy-v1.5.5\"}"
}

pub fn ollama_tags_multi_json(models: &[(&str, bool)]) -> String {
    let ts = iso_now_utc();
    let mut out = String::from("{\"models\":[");
    for (i, &(model_name, supports_vision)) in models.iter().enumerate() {
        if i > 0 { out.push(','); }
        let m = json_escape(model_name);
        let family = if supports_vision { "lucy-vlm" } else { "lucy-llm" };
        out.push_str(&format!(
            "{{\"name\":\"{m}\",\"model\":\"{m}\",\"modified_at\":\"{ts}\",\"size\":0,\"digest\":\"lucy-v155\",\"details\":{{\"format\":\"safetensors\",\"family\":\"{family}\",\"families\":[\"{family}\"],\"parameter_size\":\"auto\",\"quantization_level\":\"INT4/MXFP4\"}}}}"
        ));
    }
    out.push_str("]}");
    out
}

pub fn ollama_tags_json(model_name: &str, supports_vision: bool) -> String {
    ollama_tags_multi_json(&[(model_name, supports_vision)])
}

pub fn ollama_show_json(model_name: &str, max_seq: usize, supports_vision: bool) -> String {
    let m = json_escape(model_name);
    let caps = if supports_vision {
        "[\"completion\",\"vision\",\"thinking\"]"
    } else {
        "[\"completion\",\"thinking\"]"
    };
    format!(
        "{{\"modelfile\":\"FROM {m}\",\"details\":{{\"format\":\"safetensors\",\"family\":\"lucy\"}},\"model_info\":{{\"general.architecture\":\"lucy\",\"lucy.context_length\":{max_seq}}},\"capabilities\":{caps}}}"
    )
}

// ---------------------------------------------------------------------------
// Anthropic response / SSE emitters
// ---------------------------------------------------------------------------

pub fn anthropic_stop_reason(openai_finish: &str) -> &'static str {
    match openai_finish {
        "length" => "max_tokens",
        "stop_sequence" => "stop_sequence",
        "stop" => "end_turn",
        _ => "end_turn",
    }
}

pub fn format_anthropic_nonstream(
    msg_id: &str,
    model: &str,
    reasoning: &str,
    content: &str,
    finish_reason: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
) -> String {
    let mut blocks = String::new();
    if !reasoning.is_empty() {
        blocks.push_str(&format!("{{\"type\":\"thinking\",\"thinking\":\"{}\"}}", json_escape(reasoning)));
    }
    if !blocks.is_empty() { blocks.push(','); }
    blocks.push_str(&format!("{{\"type\":\"text\",\"text\":\"{}\"}}", json_escape(content)));
    format!(
        "{{\"id\":\"{}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"{}\",\"content\":[{}],\"stop_reason\":\"{}\",\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{},\"output_tokens\":{}}}}}",
        json_escape(msg_id), json_escape(model), blocks, anthropic_stop_reason(finish_reason), prompt_tokens, completion_tokens
    )
}

pub struct AnthropicSseWriter {
    started: bool,
    block_idx: usize,
    cur_kind: Option<u8>, // 0 = thinking, 1 = text
}

impl AnthropicSseWriter {
    pub fn new() -> Self {
        Self { started: false, block_idx: 0, cur_kind: None }
    }

    pub fn write_headers_and_start(
        &mut self,
        stream: &mut TcpStream,
        msg_id: &str,
        model: &str,
        input_tokens: usize,
    ) -> std::io::Result<()> {
        stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n")?;
        let ev = format!(
            "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"{}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"{}\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{},\"output_tokens\":0}}}}}}\n\n",
            json_escape(msg_id), json_escape(model), input_tokens
        );
        stream.write_all(ev.as_bytes())?;
        stream.flush()?;
        self.started = true;
        Ok(())
    }

    fn switch_block(&mut self, stream: &mut TcpStream, want: u8) -> std::io::Result<()> {
        if self.cur_kind == Some(want) {
            return Ok(());
        }
        if self.cur_kind.is_some() {
            let stop = format!("event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{}}}\n\n", self.block_idx);
            stream.write_all(stop.as_bytes())?;
            self.block_idx += 1;
        }
        let blk = if want == 0 {
            "{\"type\":\"thinking\",\"thinking\":\"\"}"
        } else {
            "{\"type\":\"text\",\"text\":\"\"}"
        };
        let start = format!(
            "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{},\"content_block\":{}}}\n\n",
            self.block_idx, blk
        );
        stream.write_all(start.as_bytes())?;
        self.cur_kind = Some(want);
        Ok(())
    }

    pub fn write_thinking(&mut self, stream: &mut TcpStream, s: &str) -> std::io::Result<()> {
        if s.is_empty() { return Ok(()); }
        self.switch_block(stream, 0)?;
        let ev = format!(
            "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":\"{}\"}}}}\n\n",
            self.block_idx, json_escape(s)
        );
        stream.write_all(ev.as_bytes())?;
        stream.flush()
    }

    pub fn write_text(&mut self, stream: &mut TcpStream, s: &str) -> std::io::Result<()> {
        if s.is_empty() { return Ok(()); }
        self.switch_block(stream, 1)?;
        let ev = format!(
            "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{{\"type\":\"text_delta\",\"text\":\"{}\"}}}}\n\n",
            self.block_idx, json_escape(s)
        );
        stream.write_all(ev.as_bytes())?;
        stream.flush()
    }

    pub fn finish(&mut self, stream: &mut TcpStream, finish_reason: &str, output_tokens: usize) -> std::io::Result<()> {
        if self.cur_kind.is_none() {
            self.switch_block(stream, 1)?;
        }
        let stop = format!("event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{}}}\n\n", self.block_idx);
        stream.write_all(stop.as_bytes())?;
        let delta = format!(
            "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{}\",\"stop_sequence\":null}},\"usage\":{{\"output_tokens\":{}}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
            anthropic_stop_reason(finish_reason), output_tokens
        );
        stream.write_all(delta.as_bytes())?;
        stream.flush()
    }

    pub fn write_error(&mut self, stream: &mut TcpStream, message: &str) -> std::io::Result<()> {
        let ev = format!(
            "event: error\ndata: {{\"type\":\"error\",\"error\":{{\"type\":\"api_error\",\"message\":\"{}\"}}}}\n\n",
            json_escape(message)
        );
        stream.write_all(ev.as_bytes())?;
        stream.flush()
    }
}

// ---------------------------------------------------------------------------
// Ollama response / NDJSON emitters
// ---------------------------------------------------------------------------

fn iso_now_utc() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        year, m, d, (rem / 3600) % 24, (rem / 60) % 60, rem % 60
    )
}

pub fn format_ollama_error(message: &str) -> String {
    format!("{{\"error\":\"{}\"}}\n", json_escape(message))
}

pub fn write_ollama_ndjson_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n")?;
    stream.flush()
}

pub fn format_ollama_chunk_with_reason(
    model: &str,
    is_generate: bool,
    content: &str,
    thinking: &str,
    done: bool,
    done_reason: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
) -> String {
    let ts = iso_now_utc();
    let m = json_escape(model);
    let reason = json_escape(if done_reason.is_empty() { "stop" } else { done_reason });
    if is_generate {
        if done {
            format!(
                "{{\"model\":\"{m}\",\"created_at\":\"{ts}\",\"response\":\"{}\",\"thinking\":\"{}\",\"done\":true,\"done_reason\":\"{reason}\",\"prompt_eval_count\":{},\"eval_count\":{}}}\n",
                json_escape(content), json_escape(thinking), prompt_tokens, completion_tokens
            )
        } else {
            format!(
                "{{\"model\":\"{m}\",\"created_at\":\"{ts}\",\"response\":\"{}\",\"thinking\":\"{}\",\"done\":false}}\n",
                json_escape(content), json_escape(thinking)
            )
        }
    } else if done {
        format!(
            "{{\"model\":\"{m}\",\"created_at\":\"{ts}\",\"message\":{{\"role\":\"assistant\",\"content\":\"{}\",\"thinking\":\"{}\"}},\"done\":true,\"done_reason\":\"{reason}\",\"prompt_eval_count\":{},\"eval_count\":{}}}\n",
            json_escape(content), json_escape(thinking), prompt_tokens, completion_tokens
        )
    } else {
        format!(
            "{{\"model\":\"{m}\",\"created_at\":\"{ts}\",\"message\":{{\"role\":\"assistant\",\"content\":\"{}\",\"thinking\":\"{}\"}},\"done\":false}}\n",
            json_escape(content), json_escape(thinking)
        )
    }
}

pub fn format_ollama_chunk(model: &str, is_generate: bool, content: &str, thinking: &str, done: bool, prompt_tokens: usize, completion_tokens: usize) -> String {
    format_ollama_chunk_with_reason(model, is_generate, content, thinking, done, "stop", prompt_tokens, completion_tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_anthropic_to_openai_multimodal() {
        let body = r#"{
            "model": "muse-glimmer",
            "max_tokens": 256,
            "system": "Be concise.",
            "temperature": 0.7,
            "stream": true,
            "thinking": {"type": "enabled", "budget_tokens": 512},
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                    {"type": "text", "text": "What is this?"}
                ]
            }]
        }"#;
        let (oai, model, stream) = anthropic_to_openai_json(body, "default").unwrap();
        assert_eq!(model, "muse-glimmer");
        assert!(stream);
        assert!(oai.contains("data:image/png;base64,AAAA"));
        assert!(oai.contains("\"role\":\"system\""));
        assert!(oai.contains("\"enable_thinking\":true"));
    }

    #[test]
    fn test_ollama_to_openai_chat_and_generate() {
        let chat = r#"{"model":"ml5","messages":[{"role":"user","content":"Hi","images":["BBBB"]}],"options":{"temperature":0.5,"num_predict":128}}"#;
        let (oai, model, stream) = ollama_to_openai_json(chat, "def", false).unwrap();
        assert_eq!(model, "ml5");
        assert!(stream); // Ollama defaults stream=true
        assert!(oai.contains("data:image/png;base64,BBBB"));
        assert!(oai.contains("\"max_tokens\":128"));

        let gen = r#"{"model":"ml5","prompt":"Hello","stream":false}"#;
        let (oai2, _, stream2) = ollama_to_openai_json(gen, "def", true).unwrap();
        assert!(!stream2);
        assert!(oai2.contains("\"content\":\"Hello\""));
    }
}
