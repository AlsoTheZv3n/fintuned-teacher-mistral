# Ministral-3-3B Lehrer-Finetuning

QLoRA-Finetuning von [`unsloth/Ministral-3-3B-Instruct-2512`](https://huggingface.co/unsloth/Ministral-3-3B-Instruct-2512)
zu einem **deutschsprachigen Lehrer-Modell**, lokal auf einer RTX 3080 (10 GB).

**Pipeline:** Jupyter (Unsloth QLoRA) → GGUF-Export → Ollama (lokale Inferenz)

> Das Modell Ministral-3 ist Apache-2.0-lizenziert und multilingual (Deutsch wird offiziell
> unterstützt). Es ist ein **VLM** (3,4 B Text + 0,4 B Vision); bei rein textuellem Lehrer-Datensatz
> wird nur der Text-Pfad trainiert. Für QLoRA empfiehlt sich die optimierte 4-bit-Variante
> `unsloth/Ministral-3-3B-Instruct-2512-unsloth-bnb-4bit`.

## Voraussetzungen

- **GPU:** NVIDIA Ampere+ mit ≥ 10 GB VRAM (entwickelt auf RTX 3080). CUDA-Treiber installiert.
- **[uv](https://docs.astral.sh/uv/):** Paket-/Umgebungsmanager (ersetzt `pip`/`venv`).
- **Python 3.11** (wird von uv anhand `.python-version` bereitgestellt).
- Für den GGUF-Export **Docker Desktop** (das Skript nutzt das offizielle llama.cpp-Image — kein lokaler Compiler nötig).

## Setup (uv — kein pip)

```bash
# 1. Virtuelle Umgebung anlegen (Python 3.11 aus .python-version):
uv venv

# 2. Resolvierbaren Stack installieren (torch CUDA, transformers>=5, trl, datasets, ...)
#    -> erzeugt/aktualisiert uv.lock fuer volle Reproduzierbarkeit:
uv sync

# 3. Unsloth getrennt --no-deps nachinstallieren. Unsloth pinnt eigene transitive
#    Versionen, die sonst die saubere uv-Aufloesung blockieren wuerden:
uv pip install --no-deps unsloth==2026.6.1 unsloth-zoo==2026.6.1

# 4. (optional) Smoke-Test:
uv run python -c "import torch, transformers, unsloth; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"

# 5. JupyterLab starten und das Notebook ausfuehren:
uv run jupyter lab
```

> ⚠️ Nach jedem `uv sync --reinstall` oder `uv lock --upgrade` muss Schritt 3
> (`uv pip install --no-deps unsloth ...`) wiederholt werden — `sync` entfernt nicht-verwaltete
> Pakete. Hintergrund zum `--no-deps`-Vorgehen steht als Kommentar im [pyproject.toml](pyproject.toml).

### Secrets / Umgebungsvariablen

`.env.example` nach `.env` kopieren (gitignored) und ggf. einen Hugging-Face-Token eintragen:

```bash
cp .env.example .env   # Windows: copy .env.example .env
```

### GGUF-Export (Docker — kein Compiler nötig)

Der GGUF-Export läuft **nicht** im Notebook, sondern danach über [export_gguf.ps1](scripts/export_gguf.ps1).
Das Skript nutzt das offizielle llama.cpp-Docker-Image (`ghcr.io/ggml-org/llama.cpp:full`); du
brauchst also **keine** lokale C++-Toolchain — nur ein laufendes **Docker Desktop**. Siehe
[In Ollama bringen](#in-ollama-bringen).

## Training starten

Das Finetuning läuft im Notebook (Abschnitt 8). Zwei Modi, gesteuert über `full_training`
in der `Config` (Abschnitt 2):

- **Probelauf (Default):** `full_training = False` → wenige `max_steps`, ein paar Minuten,
  prüft die Pipeline bis zum GGUF-Export.
- **Echtes Training:** `full_training = True` → `num_train_epochs` Epochen (1–3 üblich). Für
  mehr Daten zusätzlich `max_per_source = None` setzen (= alle Beispiele je Quelle).

**Interaktiv:** Notebook öffnen, `full_training` setzen, **Run All**:

```powershell
uv run jupyter lab
```

**Headless / über Nacht** (ohne UI) via [train.ps1](scripts/train.ps1):

```powershell
.\scripts\train.ps1            # echtes Training (setzt FINETUNE_FULL=1)
.\scripts\train.ps1 -Smoke     # nur Probelauf
```

Führt das Notebook als Skript aus; der Loss streamt **live** nach `train.log`. Ergebnis ist der
LoRA-Adapter (`ministral-lehrer-lora/`); Merge + GGUF + Ollama erzeugst du danach mit
[export_gguf.ps1](scripts/export_gguf.ps1).

## Ablauf des Notebooks

[`ministral3_lehrer_finetuning.ipynb`](ministral3_lehrer_finetuning.ipynb) ist in nummerierte
Abschnitte gegliedert:

1. Umgebung (Verweis auf das uv-Setup oben)
2. **Konfiguration** — alles zentral in der `Config`-Dataclass (Modell, LoRA, Training, Datenmix)
3. Modell laden (`FastModel`, 4-bit)
4. LoRA-Adapter anhängen
5. **Datenadapter-Schicht** — jede Quelle → einheitliches Chat-Format (Registry-Pattern)
6.–8. Daten laden, in Chat-Template rendern, SFT-Training
9. Schnelltest mit deutschem Prompt
10. Export: **nur LoRA-Adapter** (Merge + GGUF folgen außerhalb)
11. Merge (PEFT) + GGUF (Docker) + Ollama via `export_gguf.ps1`
12. Nächste Schritte (echtes Training, deutscher Tutor-Adapter, Quantisierung)

## In Ollama bringen

Nach dem Training (LoRA-Adapter in `ministral-lehrer-lora/`) erzeugt
[export_gguf.ps1](scripts/export_gguf.ps1) **Merge + GGUF** und legt das Ollama-Modell an:

```powershell
.\scripts\export_gguf.ps1
ollama run lehrer "Erklaere mir die Photosynthese fuer die 7. Klasse."
```

Das Skript **mergt** den LoRA per PEFT (`merge_lora.py`), konvertiert `merged → f16 → q4_k_m` per
Docker, schreibt das `Modelfile` (Vorlage: [Modelfile.template](docs/Modelfile.template)) und ruft
`ollama create lehrer` auf. Voraussetzungen: laufendes Docker Desktop + die uv-Umgebung.

## Projektstruktur

```
.
├── ministral3_lehrer_finetuning.ipynb   # Haupt-Notebook (Training-Pipeline)
├── README.md  ·  LICENSE  ·  CITATION.cff
├── pyproject.toml  ·  uv.lock  ·  .python-version    # uv-Projekt
├── .gitignore  ·  .gitattributes  ·  .env.example
├── scripts/
│   ├── train.ps1                 # Headless-Training (Live-Loss): Probelauf/echt
│   ├── export_gguf.ps1           # Merge (PEFT) + GGUF (Docker) + Ollama-Modell
│   ├── merge_lora.py             # PEFT-Merge LoRA -> 16-bit (von export_gguf.ps1 genutzt)
│   ├── serve.ps1                 # Serving + Chat-UI + Browser starten (WORKING-Pfad)
│   ├── serve_model.py            # transformers-Inferenzserver (Ollama-kompatibel)
│   ├── chat_ui.py                # Moderne Chat-UI (Streaming, Markdown, Logging)
│   └── eval_model.py             # Qualitaets-Eval (deutsche Prompts + Heuristiken)
├── docs/
│   ├── DATENQUELLEN.md           # Trainingsdaten: Lizenzen, Umfang, Zitate
│   └── Modelfile.template        # Ollama-Vorlage (generiertes Modelfile ist gitignored)
└── (gitignored)  ministral-lehrer-lora/  ministral-lehrer-gguf/  chats/  eval_results/  .venv/
```

## Trainingsdaten & Lizenz

Quellen, Lizenzen, Umfang und Zitate: **[DATENQUELLEN.md](docs/DATENQUELLEN.md)**.

> ⚠️ **Wichtig:** Der Code steht unter [MIT](LICENSE). Das **trainierte Modell** erbt jedoch die
> Datensatz-Lizenzen. Da **SciQ = CC-BY-NC** (NonCommercial) im Standard-Mix ist, ist das
> resultierende Modell **nicht kommerziell** nutzbar, solange SciQ enthalten ist. Details in
> [DATENQUELLEN.md](docs/DATENQUELLEN.md#lizenz-konsequenzen-fürs-modell).

## Lizenz

[MIT](LICENSE) für den Pipeline-Code. Basismodell Ministral-3: Apache 2.0 (Mistral AI).
Datensätze: siehe [DATENQUELLEN.md](docs/DATENQUELLEN.md).
