#!/usr/bin/env python
"""Moderne Single-Page Chat-UI fuer das fine-getunte Ollama-Modell + Chat-Logging.

Kleiner lokaler Webserver (nur stdlib): serviert eine moderne Chat-Oberflaeche mit
Streaming + Markdown und leitet Anfragen an Ollama weiter. JEDER Turn (und jede
👍/👎-Bewertung) wird nach chats/chatlog.jsonl geloggt -- fuer Debugging/Qualitaetsanalyse.

Start:
    uv run python chat_ui.py            # -> http://localhost:8765
    $env:PORT=9000; uv run python chat_ui.py
"""
import json, os, time, datetime, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OLLAMA  = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
PORT    = int(os.environ.get("PORT", "8765"))
LOGDIR  = "chats"
LOGFILE = os.path.join(LOGDIR, "chatlog.jsonl")
os.makedirs(LOGDIR, exist_ok=True)

DEFAULT_SYSTEM = ("Du bist ein geduldiger, freundlicher Lehrer. Antworte auf Deutsch und duze "
                  "die Lernenden (sage 'du', nicht 'Sie'). Erklaere klar und Schritt fuer Schritt "
                  "und gib bei Aufgaben ein konkretes, vorgerechnetes Beispiel. Frage am Ende kurz "
                  "nach, ob es verstanden wurde.")


def log_event(obj):
    obj["ts"] = datetime.datetime.now().isoformat(timespec="seconds")
    with open(LOGFILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def ollama_get(path):
    with urllib.request.urlopen(OLLAMA + path, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


HTML = r"""<!doctype html>
<html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lehrer · Human Testing</title>
<link rel="preconnect" href="https://cdn.jsdelivr.net">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/highlightjs/cdn-release@11.9.0/build/styles/github-dark.min.css">
<script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/dompurify@3.0.9/dist/purify.min.js"></script>
<script src="https://cdn.jsdelivr.net/gh/highlightjs/cdn-release@11.9.0/build/highlight.min.js"></script>
<style>
  :root{
    --bg:#0b0d11; --bg2:#11141a; --panel:#161a22; --line:#232936; --line2:#2c3442;
    --txt:#e7e9ee; --muted:#8a93a4; --accent:#6d8bff; --accent2:#8a6dff;
    --user:#243049; --bot:#161a22; --ok:#3ecf8e; --warn:#ffb454; --danger:#ff6b6b;
    --radius:16px; --shadow:0 8px 30px rgba(0,0,0,.35);
  }
  *{box-sizing:border-box} html,body{height:100%}
  body{margin:0;background:radial-gradient(1200px 600px at 50% -10%,#161a26 0%,var(--bg) 55%);
    color:var(--txt);font:15px/1.6 system-ui,'Segoe UI',Inter,Roboto,sans-serif;display:flex;flex-direction:column;height:100vh;overflow:hidden}

  header{display:flex;align-items:center;gap:14px;padding:12px 18px;background:rgba(17,20,26,.7);
    backdrop-filter:blur(10px);border-bottom:1px solid var(--line);z-index:5}
  .brand{display:flex;align-items:center;gap:10px;font-weight:650;letter-spacing:.2px}
  .brand .logo{width:30px;height:30px;border-radius:9px;display:grid;place-items:center;
    background:linear-gradient(135deg,var(--accent),var(--accent2));font-size:17px}
  .spacer{flex:1}
  select,button,textarea,input{font:inherit;color:var(--txt);background:var(--bg2);border:1px solid var(--line2);border-radius:10px;padding:8px 12px;outline:none}
  select:focus,textarea:focus,input:focus{border-color:var(--accent)}
  .btn{cursor:pointer;border:1px solid var(--line2);background:var(--panel);transition:.15s}
  .btn:hover{border-color:var(--accent);background:#1b2130}
  .btn.primary{background:linear-gradient(135deg,var(--accent),var(--accent2));border:none;color:#fff;font-weight:600}
  .btn.primary:hover{filter:brightness(1.08)}
  .iconbtn{cursor:pointer;background:transparent;border:none;color:var(--muted);padding:4px 7px;border-radius:8px;font-size:13px}
  .iconbtn:hover{background:#222838;color:var(--txt)}
  .pill{font-size:12px;color:var(--muted);display:flex;align-items:center;gap:6px}
  .dot{width:8px;height:8px;border-radius:50%;background:var(--ok);box-shadow:0 0 8px var(--ok)}
  .dot.off{background:var(--danger);box-shadow:0 0 8px var(--danger)}

  /* settings drawer */
  #settings{max-height:0;overflow:hidden;transition:max-height .25s ease;background:var(--panel);border-bottom:1px solid var(--line)}
  #settings.open{max-height:240px}
  .settings-inner{padding:14px 18px;display:flex;flex-direction:column;gap:6px;max-width:820px;margin:0 auto}
  #sys{width:100%;min-height:90px;resize:vertical;line-height:1.5}

  main{flex:1;overflow-y:auto;scroll-behavior:smooth}
  .col{max-width:820px;margin:0 auto;padding:26px 18px 10px;display:flex;flex-direction:column;gap:22px}

  .row{display:flex;gap:12px;align-items:flex-start}
  .row.user{flex-direction:row-reverse}
  .avatar{width:34px;height:34px;border-radius:10px;flex:none;display:grid;place-items:center;font-size:18px}
  .avatar.bot{background:linear-gradient(135deg,#2a3350,#3a2f57);border:1px solid var(--line2)}
  .avatar.user{background:#22304b;border:1px solid var(--line2)}
  .bubble{padding:13px 16px;border-radius:var(--radius);max-width:calc(100% - 60px);box-shadow:var(--shadow);border:1px solid var(--line)}
  .user .bubble{background:linear-gradient(135deg,#26314c,#222b43);border-color:#314063}
  .bot .bubble{background:var(--bot)}
  .bubble.md{overflow-wrap:anywhere}
  .bubble.md p{margin:.4em 0}
  .bubble.md p:first-child{margin-top:0}.bubble.md p:last-child{margin-bottom:0}
  .bubble.md pre{background:#0c0f15;border:1px solid var(--line2);border-radius:12px;padding:12px 14px;overflow:auto;margin:.6em 0}
  .bubble.md code{font-family:'JetBrains Mono',Consolas,monospace;font-size:13px}
  .bubble.md :not(pre)>code{background:#0c0f15;border:1px solid var(--line2);padding:1px 6px;border-radius:6px}
  .bubble.md ul,.bubble.md ol{margin:.4em 0;padding-left:1.4em}
  .bubble.md h1,.bubble.md h2,.bubble.md h3{margin:.6em 0 .3em;line-height:1.3}
  .bubble.md table{border-collapse:collapse;margin:.5em 0}.bubble.md td,.bubble.md th{border:1px solid var(--line2);padding:4px 9px}
  .bubble.md blockquote{border-left:3px solid var(--accent);margin:.5em 0;padding:.1em .9em;color:var(--muted)}
  .meta{display:flex;gap:6px;align-items:center;margin-top:7px;font-size:12px;color:var(--muted);opacity:0;transition:.15s}
  .row:hover .meta{opacity:1}
  .meta .tag{padding:2px 8px;border-radius:999px;background:#0e1219;border:1px solid var(--line2)}
  .meta .warn{color:var(--warn);border-color:#5a4420}

  .typing span{display:inline-block;width:7px;height:7px;margin-right:4px;border-radius:50%;background:var(--muted);animation:blink 1.2s infinite both}
  .typing span:nth-child(2){animation-delay:.2s}.typing span:nth-child(3){animation-delay:.4s}
  @keyframes blink{0%,80%,100%{opacity:.25}40%{opacity:1}}
  .cursor{display:inline-block;width:7px;height:1.05em;background:var(--accent);margin-left:2px;vertical-align:text-bottom;animation:blink 1s steps(2) infinite}

  /* empty state */
  .empty{margin:auto;text-align:center;max-width:640px;padding:40px 16px;color:var(--muted)}
  .empty h1{font-size:26px;color:var(--txt);margin:.2em 0;font-weight:680}
  .chips{display:flex;flex-wrap:wrap;gap:10px;justify-content:center;margin-top:22px}
  .chip{cursor:pointer;background:var(--panel);border:1px solid var(--line2);border-radius:12px;padding:11px 14px;text-align:left;color:var(--txt);transition:.15s;max-width:260px}
  .chip:hover{border-color:var(--accent);transform:translateY(-1px)}
  .chip b{display:block;font-size:13px;color:var(--accent)}.chip span{font-size:13px;color:var(--muted)}

  footer{padding:12px 18px 18px;background:linear-gradient(0deg,var(--bg) 40%,transparent)}
  .composer{max-width:820px;margin:0 auto;display:flex;gap:10px;align-items:flex-end;
    background:var(--panel);border:1px solid var(--line2);border-radius:18px;padding:8px 8px 8px 14px;box-shadow:var(--shadow)}
  .composer:focus-within{border-color:var(--accent)}
  #inp{flex:1;border:none;background:transparent;resize:none;max-height:200px;padding:8px 0;font-size:15px}
  .hint{max-width:820px;margin:8px auto 0;text-align:center;font-size:12px;color:var(--muted)}
  ::-webkit-scrollbar{width:10px}::-webkit-scrollbar-thumb{background:#222838;border-radius:8px;border:2px solid var(--bg)}
</style></head><body>
<header>
  <div class="brand"><div class="logo">🎓</div> Lehrer <span style="color:var(--muted);font-weight:400">· Human Testing</span></div>
  <label class="pill">Modell <select id="model"></select></label>
  <span class="pill"><span class="dot" id="ollamaDot"></span><span id="ollamaState">Ollama</span></span>
  <div class="spacer"></div>
  <button class="iconbtn" onclick="toggleSettings()" title="System-Prompt">⚙ System</button>
  <button class="btn" onclick="newChat()">＋ Neuer Chat</button>
</header>

<div id="settings"><div class="settings-inner">
  <label style="font-size:13px;color:var(--muted)">System-Prompt (gilt fuer den naechsten neuen Chat)</label>
  <textarea id="sys"></textarea>
</div></div>

<main id="main"><div class="col" id="chat"></div></main>

<footer>
  <div class="composer">
    <textarea id="inp" rows="1" placeholder="Frage an den Lehrer stellen…"></textarea>
    <button class="btn primary" id="send" onclick="onSend()">Senden ▸</button>
  </div>
  <div class="hint">Enter = senden · Shift+Enter = neue Zeile · Antworten + 👍/👎 werden in <code>chats/chatlog.jsonl</code> geloggt</div>
</footer>

<script>
const DEFAULT_SYSTEM = %SYSTEM%;
let messages = [];          // {role, content}
let generating = false, abortCtrl = null;
const chat=document.getElementById('chat'), inp=document.getElementById('inp'),
      sys=document.getElementById('sys'), modelSel=document.getElementById('model'),
      sendBtn=document.getElementById('send'), main=document.getElementById('main');
sys.value = DEFAULT_SYSTEM;

const EXAMPLES = [
  ["Pythagoras","Erklaere den Satz des Pythagoras fuer die 8. Klasse mit einem Beispiel."],
  ["Bruchrechnen","Wie addiert man 1/2 und 1/3? Erklaere es Schritt fuer Schritt."],
  ["Photosynthese","Was ist Photosynthese? Erklaere es einfach fuer die 7. Klasse."],
  ["Grammatik","Was ist der Unterschied zwischen Dativ und Akkusativ? Gib Beispiele."],
];

if(window.marked) marked.setOptions({breaks:true});
function md(t){
  if(window.marked && window.DOMPurify){
    const html = DOMPurify.sanitize(marked.parse(t||''));
    return html;
  }
  const d=document.createElement('div'); d.textContent=t||''; return d.innerHTML;
}
function highlight(el){ if(window.hljs) el.querySelectorAll('pre code').forEach(b=>{try{hljs.highlightElement(b);}catch(e){}}); }

function toggleSettings(){ document.getElementById('settings').classList.toggle('open'); }
function atBottom(){ return main.scrollHeight - main.scrollTop - main.clientHeight < 80; }
function scrollDown(force){ if(force||atBottom()) main.scrollTop = main.scrollHeight; }

function showEmpty(){
  chat.innerHTML = `<div class="empty"><div class="logo" style="width:54px;height:54px;border-radius:16px;margin:0 auto 14px;display:grid;place-items:center;font-size:30px;background:linear-gradient(135deg,var(--accent),var(--accent2))">🎓</div>
    <h1>Womit kann ich helfen?</h1><div>Teste den fine-getunten Lehrer. Stell eine Schulfrage – oder waehle ein Beispiel.</div>
    <div class="chips">${EXAMPLES.map((e,i)=>`<div class="chip" onclick="useExample(${i})"><b>${e[0]}</b><span>${e[1]}</span></div>`).join('')}</div></div>`;
}
function useExample(i){ inp.value=EXAMPLES[i][1]; inp.focus(); autosize(); }

function addRow(role){
  if(chat.querySelector('.empty')) chat.innerHTML='';
  const row=document.createElement('div'); row.className='row '+role;
  const av=document.createElement('div'); av.className='avatar '+(role==='user'?'user':'bot'); av.textContent=role==='user'?'🙋':'🎓';
  const wrap=document.createElement('div'); wrap.style.minWidth='0';
  const bub=document.createElement('div'); bub.className='bubble md';
  wrap.appendChild(bub); row.appendChild(av); row.appendChild(wrap); chat.appendChild(row);
  return {row,bub,wrap};
}

async function loadModels(){
  try{
    const d=await (await fetch('/api/models')).json();
    modelSel.innerHTML=''; (d.models||[]).forEach(m=>{const o=document.createElement('option');o.value=o.textContent=m;modelSel.appendChild(o);});
    const pref=[...modelSel.options].find(o=>o.value.startsWith('lehrer')); if(pref) modelSel.value=pref.value;
    document.getElementById('ollamaState').textContent = (d.models&&d.models.length)?'Ollama verbunden':'Ollama: keine Modelle';
    document.getElementById('ollamaDot').classList.toggle('off', !(d.models&&d.models.length));
  }catch(e){ document.getElementById('ollamaState').textContent='Ollama offline'; document.getElementById('ollamaDot').classList.add('off'); }
}

function newChat(){ messages=[]; showEmpty(); inp.focus(); }

function autosize(){ inp.style.height='auto'; inp.style.height=Math.min(inp.scrollHeight,200)+'px'; }
inp.addEventListener('input',autosize);
inp.addEventListener('keydown',e=>{ if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();onSend();} });

function setGenerating(on){
  generating=on; sendBtn.textContent=on?'■ Stop':'Senden ▸';
  sendBtn.classList.toggle('primary',!on);
}
function onSend(){ if(generating){ if(abortCtrl) abortCtrl.abort(); return; } send(); }

async function send(){
  const q=inp.value.trim(); if(!q) return; inp.value=''; autosize();
  if(messages.length===0 && sys.value.trim()) messages.push({role:'system',content:sys.value.trim()});
  messages.push({role:'user',content:q});
  addRow('user').bub.textContent=q; scrollDown(true);

  const {row,bub}=addRow('bot');
  bub.innerHTML='<div class="typing"><span></span><span></span><span></span></div>';
  setGenerating(true); scrollDown(true);

  let text='', meta={}; abortCtrl=new AbortController();
  try{
    const resp=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({model:modelSel.value,messages}),signal:abortCtrl.signal});
    const reader=resp.body.getReader(); const dec=new TextDecoder(); let buf='';
    while(true){
      const {done,value}=await reader.read(); if(done) break;
      buf+=dec.decode(value,{stream:true}); let i;
      while((i=buf.indexOf('\n'))>=0){
        const line=buf.slice(0,i).trim(); buf=buf.slice(i+1); if(!line) continue;
        let o; try{o=JSON.parse(line);}catch(e){continue;}
        if(o.message&&o.message.content){ text+=o.message.content; bub.innerHTML=md(text)+'<span class="cursor"></span>'; scrollDown(); }
        if(o.error){ text+='\n\n**[Fehler: '+o.error+']**'; bub.innerHTML=md(text); }
        if(o.done){ meta={done_reason:o.done_reason,eval_count:o.eval_count,duration_ms:o.duration_ms}; }
      }
    }
  }catch(e){ if(e.name!=='AbortError') text+='\n\n**[Verbindungsfehler: '+e+']**'; }

  bub.innerHTML=md(text||'[leer]'); highlight(bub);
  messages.push({role:'assistant',content:text});
  addMeta(row,bub,meta,messages.length-1);
  setGenerating(false); abortCtrl=null; scrollDown();
}

function addMeta(row,bub,meta,idx){
  const m=document.createElement('div'); m.className='meta';
  const bits=[];
  if(meta.eval_count) bits.push(`<span class="tag">${meta.eval_count} tok</span>`);
  if(meta.duration_ms) bits.push(`<span class="tag">${(meta.duration_ms/1000).toFixed(1)} s</span>`);
  if(meta.done_reason==='length') bits.push(`<span class="tag warn">⚠ kein Stop</span>`);
  m.innerHTML=bits.join('');
  const cp=document.createElement('button'); cp.className='iconbtn'; cp.textContent='⧉ Kopieren';
  cp.onclick=()=>{navigator.clipboard.writeText(messages[idx].content);cp.textContent='✓ kopiert';setTimeout(()=>cp.textContent='⧉ Kopieren',1200);};
  const up=document.createElement('button'); up.className='iconbtn'; up.textContent='👍';
  const dn=document.createElement('button'); dn.className='iconbtn'; dn.textContent='👎';
  up.onclick=()=>rate(idx,'up',up); dn.onclick=()=>rate(idx,'down',dn);
  m.append(cp,up,dn); bub.after(m);
}
function rate(idx,val,btn){
  fetch('/api/rate',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({model:modelSel.value,rating:val,turn:messages.slice(0,idx+1)})});
  btn.textContent=val==='up'?'👍 ✓':'👎 ✓';
}

loadModels(); showEmpty(); autosize();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # Verbindung schliesst pro Request -> Streaming via close

    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            page = HTML.replace("%SYSTEM%", json.dumps(DEFAULT_SYSTEM))
            self._send(200, page, "text/html; charset=utf-8")
        elif self.path == "/api/models":
            try:
                tags = ollama_get("/api/tags")
                names = [m["name"] for m in tags.get("models", [])]
                self._send(200, json.dumps({"models": names}))
            except Exception as e:
                self._send(200, json.dumps({"models": [], "error": str(e)}))
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/api/chat":
            self._stream_chat(data)
        elif self.path == "/api/rate":
            log_event({"type": "rating", **data})
            self._send(200, json.dumps({"ok": True}))
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def _stream_chat(self, data):
        model = data.get("model", "lehrer")
        messages = data.get("messages", [])
        # Default-Cap, damit die UI nicht an einem nicht-stoppenden Modell endlos haengt;
        # der Client darf ueberschreiben.
        options = {"temperature": 0.15, "num_predict": 800}
        options.update(data.get("options") or {})
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        full, done_reason, eval_count = [], None, None
        t0 = time.time()
        try:
            req = urllib.request.Request(
                OLLAMA + "/api/chat",
                data=json.dumps({"model": model, "messages": messages,
                                 "stream": True, "options": options}).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=600) as resp:
                for line in resp:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    delta = obj.get("message", {}).get("content", "")
                    if delta:
                        full.append(delta)
                    if obj.get("done"):
                        done_reason = obj.get("done_reason")
                        eval_count = obj.get("eval_count")
                        obj["duration_ms"] = int((time.time() - t0) * 1000)
                    self.wfile.write((json.dumps(obj) + "\n").encode("utf-8"))
                    self.wfile.flush()
            log_event({"type": "chat", "model": model, "messages": messages,
                       "response": "".join(full), "done_reason": done_reason,
                       "eval_count": eval_count, "duration_ms": int((time.time() - t0) * 1000)})
        except Exception as e:
            try:
                self.wfile.write((json.dumps({"error": str(e), "done": True}) + "\n").encode("utf-8"))
                self.wfile.flush()
            except Exception:
                pass
            log_event({"type": "error", "model": model, "messages": messages,
                       "response": "".join(full), "error": str(e)})

    def log_message(self, *args):
        pass  # ruhig halten


if __name__ == "__main__":
    print(f"Chat-UI:  http://localhost:{PORT}")
    print(f"Ollama:   {OLLAMA}")
    print(f"Log:      {LOGFILE}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
