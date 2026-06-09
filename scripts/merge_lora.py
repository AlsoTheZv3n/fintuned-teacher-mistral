"""Merge des trainierten LoRA-Adapters in das Basismodell (16-bit, HF-Format).

Umgeht den Unsloth-VLM-Save-Bug ("# of LoRAs ... does not match # of saved modules = 0")
durch einen sauberen PEFT-Merge mit transformers + peft. Ergebnis ist ein vollstaendiges
HF-Modell, das llama.cpp/export_gguf.ps1 zu GGUF konvertieren kann.

Hinweis: transformers 5.x speichert die Mistral3-Tensoren mit einem zusaetzlichen 'model.'-
Prefix, den der llama.cpp-Konverter nicht erwartet (er will die Basis-Benennung wie
'language_model.model.embed_tokens.weight'). Am Ende normalisieren wir die Keys daher.
"""
import os
import gc
import glob
import json
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel

BASE = "unsloth/Ministral-3-3B-Instruct-2512"
LORA = "ministral-lehrer-lora"
OUT  = "ministral-lehrer-merged"

print("[1/5] Lade Basismodell (bf16, CPU) ...", flush=True)
model = AutoModelForImageTextToText.from_pretrained(
    BASE,
    dtype             = torch.bfloat16,
    low_cpu_mem_usage = True,
)

print("[2/5] Wende LoRA-Adapter an + merge ...", flush=True)
model = PeftModel.from_pretrained(model, LORA)
model = model.merge_and_unload()

print(f"[3/5] Speichere merged Modell -> {OUT}", flush=True)
model.save_pretrained(OUT, safe_serialization=True)

print("[4/5] Speichere Processor/Tokenizer ...", flush=True)
AutoProcessor.from_pretrained(BASE).save_pretrained(OUT)
# tokenizer_class "TokenizersBackend" (transformers 5.x) kennt der aeltere transformers im
# llama.cpp-Konverter nicht -> auf PreTrainedTokenizerFast setzen (laedt tokenizer.json generisch).
_tcfg = os.path.join(OUT, "tokenizer_config.json")
if os.path.exists(_tcfg):
    _s = open(_tcfg, encoding="utf-8").read()
    open(_tcfg, "w", encoding="utf-8").write(_s.replace('"TokenizersBackend"', '"PreTrainedTokenizerFast"'))

print("[5/5] Normalisiere Tensor-Keys ('model.'-Prefix strippen) ...", flush=True)
for sf in glob.glob(os.path.join(OUT, "*.safetensors")):
    sd = load_file(sf)
    if any(k.startswith("model.") for k in sd):
        sd = {(k[6:] if k.startswith("model.") else k): v for k, v in sd.items()}
        tmp = sf + ".tmp"
        save_file(sd, tmp, metadata={"format": "pt"})  # Temp -> Windows-mmap-sicher
        del sd
        gc.collect()
        os.replace(tmp, sf)
# Falls in mehrere Shards gesplittet wurde, die weight_map im Index ebenfalls anpassen.
idxp = os.path.join(OUT, "model.safetensors.index.json")
if os.path.exists(idxp):
    j = json.load(open(idxp, encoding="utf-8"))
    j["weight_map"] = {(k[6:] if k.startswith("model.") else k): v
                       for k, v in j["weight_map"].items()}
    json.dump(j, open(idxp, "w", encoding="utf-8"))

print("MERGE_DONE ->", OUT, flush=True)
