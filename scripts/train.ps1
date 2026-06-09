# Headless-Finetuning mit LIVE-Fortschritt.
#
# Konvertiert das Notebook zu einem Skript und fuehrt es mit `python -u` (ungepuffert) aus,
# damit der Trainer-Loss PRO STEP live nach Konsole + train.log streamt. (nbconvert --execute
# wuerde den Zell-Output erst am Ende schreiben -> kein Live-Fortschritt.)
#
# Ablauf im Notebook: Modell -> LoRA -> Daten -> Training -> Inferenz-Test -> LoRA speichern.
# Ergebnis: ministral-lehrer-lora\   (Merge + GGUF danach via .\scripts\export_gguf.ps1)
#
# Nutzung (vom Projekt-Root ausfuehren):
#   .\scripts\train.ps1            # ECHTES Training  (FINETUNE_FULL=1 -> num_train_epochs)
#   .\scripts\train.ps1 -Smoke     # nur Probelauf    (max_steps, schneller Pipeline-Test)
#
# Live mitlesen (zweites Terminal):  Get-Content train.log -Wait -Tail 30

param([switch]$Smoke)

$ErrorActionPreference = "Stop"

$env:FINETUNE_FULL = if ($Smoke) { "0" } else { "1" }
$modus = if ($Smoke) { "Probelauf (Smoke-Test)" } else { "ECHTES Training" }

Write-Host "Starte $modus ...  Live-Log -> train.log  (mitlesen: Get-Content train.log -Wait -Tail 30)"

# Notebook -> Skript (exakt derselbe Zell-Code), damit der Output live streamt.
uv run jupyter nbconvert --to script --output _train_run ministral3_lehrer_finetuning.ipynb | Out-Null
# Dem Notebook fehlen Sprach-Metadaten -> nbconvert schreibt evtl. _train_run.txt. Auf .py ziehen:
if (Test-Path _train_run.txt) { Move-Item -Force _train_run.txt _train_run.py }

# -u = ungepuffert -> Loss erscheint sofort. 2>&1 fuehrt stderr (tqdm) mit zusammen.
uv run python -u _train_run.py 2>&1 | Tee-Object -FilePath train.log

Write-Host ""
Write-Host "Fertig. Artefakt: ministral-lehrer-lora\"
Write-Host "Naechster Schritt:  .\scripts\export_gguf.ps1   (GGUF + Ollama-Modell 'lehrer')"
