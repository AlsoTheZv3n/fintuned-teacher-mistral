#!/usr/bin/env python
"""Lokaler Inferenz-Server fuer das fine-getunte Modell via transformers (Ollama-kompatibel).

Warum: Die GGUF/Ollama-Tokenisierung zersplittert die Mistral-Control-Tokens ([INST] etc.)
-> kaputter Chat. transformers tokenisiert korrekt -> dieses Serving liefert den echten
deutschen Lehrer. Es spricht eine Ollama-kompatible /api/chat (+ /api/tags) und proxyt
alle anderen Modelle ans echte Ollama weiter, sodass die bestehende chat_ui.py einfach
hierauf zeigen kann.

Start:
    uv run python serve_model.py            # -> http://localhost:11435 , Modell 'lehrer-hf'
UI darauf zeigen (zweites Terminal):
    $env:OLLAMA_HOST="http://localhost:11435"; uv run python chat_ui.py
"""
import os, json, time, threading, datetime, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT       = int(os.environ.get("PORT", "11435"))
REAL_OLLAMA = os.environ.get("REAL_OLLAMA", "http://localhost:11434")
BASE       = os.environ.get("BASE_MODEL", "unsloth/Ministral-3-3B-Instruct-2512")
LORA       = os.environ.get("LORA_DIR", "ministral-lehrer-lora")
MODEL_NAME = "lehrer-hf"

print(f"[serve_model] Lade Basismodell 4-bit + LoRA '{LORA}' ... (dauert ~30-60s)", flush=True)
import torch
from transformers import (AutoModelForImageTextToText, AutoProcessor,
                          BitsAndBytesConfig, TextIteratorStreamer)
from peft import PeftModel

_bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                          bnb_4bit_compute_dtype=torch.bfloat16)
_base = AutoModelForImageTextToText.from_pretrained(BASE, quantization_config=_bnb,
                                                    device_map="cuda")
model = PeftModel.from_pretrained(_base, LORA)
model.eval()
proc = AutoProcessor.from_pretrained(BASE)
_tok = getattr(proc, "tokenizer", proc)
_gen_lock = threading.Lock()   # eine GPU-Generierung gleichzeitig
print("[serve_model] Modell geladen, bereit.", flush=True)


def _now():
    return datetime.datetime.now().isoformat()


def generate_tokens(messages, options):
    """Yield Text-Stuecke (Tokens) -- exakt der getestete transformers-Pfad."""
    text = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = proc(text=text, return_tensors="pt").to(model.device)
    streamer = TextIteratorStreamer(_tok, skip_prompt=True, skip_special_tokens=True)
    kwargs = dict(**inputs, streamer=streamer,
                  max_new_tokens=int(options.get("num_predict") or 512),
                  do_sample=True,
                  temperature=float(options.get("temperature", 0.15)),
                  top_p=float(options.get("top_p", 0.95)))
    t = threading.Thread(target=model.generate, kwargs=kwargs)
    t.start()
    try:
        for piece in streamer:
            if piece:
                yield piece
    finally:
        t.join()


def ollama_request(method, path, body=None, timeout=600):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(REAL_OLLAMA + path, data=data,
                                 headers={"Content-Type": "application/json"}, method=method)
    return urllib.request.urlopen(req, timeout=timeout)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def _json(self, code, obj):
        b = json.dumps(obj).encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == "/api/tags":
            models = []
            try:
                with ollama_request("GET", "/api/tags", timeout=15) as r:
                    models = json.loads(r.read().decode("utf-8")).get("models", [])
            except Exception:
                pass
            models = [{"name": MODEL_NAME, "model": MODEL_NAME, "details": {"family": "ministral3-hf"}}] + models
            self._json(200, {"models": models})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/api/chat" and data.get("model") == MODEL_NAME:
            self._chat_local(data)
        elif self.path in ("/api/chat", "/api/generate", "/api/show", "/api/embeddings"):
            self._proxy(data)   # andere Modelle -> echtes Ollama
        else:
            self._json(404, {"error": "not found"})

    def _chat_local(self, data):
        messages = data.get("messages", [])
        options = data.get("options") or {}
        stream = data.get("stream", True)
        t0 = time.time()
        with _gen_lock:
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.end_headers()
                n = 0
                try:
                    for piece in generate_tokens(messages, options):
                        n += 1
                        line = {"model": MODEL_NAME, "created_at": _now(),
                                "message": {"role": "assistant", "content": piece}, "done": False}
                        self.wfile.write((json.dumps(line) + "\n").encode("utf-8")); self.wfile.flush()
                    final = {"model": MODEL_NAME, "created_at": _now(),
                             "message": {"role": "assistant", "content": ""}, "done": True,
                             "done_reason": "stop", "eval_count": n,
                             "total_duration": int((time.time() - t0) * 1e9)}
                    self.wfile.write((json.dumps(final) + "\n").encode("utf-8")); self.wfile.flush()
                except Exception as e:
                    try:
                        self.wfile.write((json.dumps({"error": str(e), "done": True}) + "\n").encode("utf-8"))
                    except Exception:
                        pass
            else:
                full = "".join(generate_tokens(messages, options))
                self._json(200, {"model": MODEL_NAME, "created_at": _now(),
                                 "message": {"role": "assistant", "content": full},
                                 "done": True, "done_reason": "stop",
                                 "eval_count": len(full.split())})

    def _proxy(self, data):
        # 1:1 an echtes Ollama weiterreichen (Stream durchschleifen).
        try:
            with ollama_request("POST", self.path, body=data) as r:
                self.send_response(200)
                self.send_header("Content-Type", r.headers.get("Content-Type", "application/x-ndjson"))
                self.end_headers()
                while True:
                    chunk = r.read(4096)
                    if not chunk:
                        break
                    self.wfile.write(chunk); self.wfile.flush()
        except Exception as e:
            self._json(200, {"error": f"proxy: {e}", "done": True})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"[serve_model] http://localhost:{PORT}  | Modell '{MODEL_NAME}' (transformers) | Proxy -> {REAL_OLLAMA}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
