# LoRA -> 16-bit-Merge -> GGUF -> quantisiert -> Ollama-Modell.  Self-contained.
#
# Warum so: (1) Unsloths save_pretrained_merged hat bei diesem VLM einen Bug -> Merge per PEFT
# (merge_lora.py). (2) Der GGUF-Konverter braucht mistral_common fuer Ministral-3; das fehlt im
# Docker-Image, ist aber in der uv-Umgebung -> Konvertierung LOKAL mit uv, nur Quantisierung in
# Docker (kein lokaler C++-Compiler noetig).
#
# Voraussetzung: uv-Umgebung eingerichtet (uv sync + unsloth) und Docker Desktop laeuft.
# Eingabe: ministral-lehrer-lora  (aus dem Training).  Alle Zwischenstaende sind regenerierbar.
#
# Nutzung (vom Projekt-Root ausfuehren):
#   .\scripts\export_gguf.ps1                  # Standard: q4_k_m, Ollama-Modell 'lehrer'
#   .\scripts\export_gguf.ps1 -Quant q5_k_m    # andere Quantisierung
#   .\scripts\export_gguf.ps1 -ModelName lehrer-de

param(
    [string]$MergedDir = "ministral-lehrer-merged",
    [string]$LoraDir   = "ministral-lehrer-lora",
    [string]$OutDir    = "ministral-lehrer-gguf",
    [string]$Quant     = "q4_k_m",
    [string]$ModelName = "lehrer",
    [string]$Image     = "ghcr.io/ggml-org/llama.cpp:full",
    [string]$ConvTools = "_llamacpp"
)

$ErrorActionPreference = "Stop"
# Native Exit-Codes (uv/docker/ollama) sollen das Skript stoppen, nicht stumm weiterlaufen:
$PSNativeCommandUseErrorActionPreference = $true

$f16  = "$OutDir/ministral-lehrer-f16.gguf"
$qout = "$OutDir/ministral-lehrer-$Quant.gguf"

# [0/5] 16-bit-Merge erzeugen, falls noch nicht vorhanden (PEFT-Merge, umgeht Unsloth-VLM-Bug).
if (-not (Test-Path $MergedDir)) {
    if (-not (Test-Path $LoraDir)) {
        throw "Weder '$MergedDir' noch '$LoraDir' vorhanden -- erst das Training laufen lassen (.\scripts\train.ps1)."
    }
    Write-Host "[0/5] Merge LoRA '$LoraDir' -> 16-bit '$MergedDir' (PEFT) ..."
    uv run python -u "$PSScriptRoot\merge_lora.py"
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# [1/5] llama.cpp-Konverter aus dem Docker-Image holen (einmalig; regenerierbar/gitignored).
if (-not (Test-Path "$ConvTools/convert_hf_to_gguf.py")) {
    Write-Host "[1/5] Hole llama.cpp-Konverter aus $Image ..."
    docker pull $Image | Out-Null
    $cid = docker create $Image
    New-Item -ItemType Directory -Force -Path $ConvTools | Out-Null
    docker cp "${cid}:/app/convert_hf_to_gguf.py" "$ConvTools/" | Out-Null
    docker cp "${cid}:/app/conversion" "$ConvTools/conversion" | Out-Null
    docker cp "${cid}:/app/gguf-py"    "$ConvTools/gguf-py"    | Out-Null
    docker rm $cid | Out-Null
}

# [2/5] Konvertiere LOKAL mit der uv-Umgebung (transformers + mistral_common -> korrekter
#       Tokenizer-/Vokabular-Pfad fuer Ministral-3). Schreibt f16-GGUF.
Write-Host "[2/5] Konvertiere '$MergedDir' -> f16-GGUF (lokal, uv) ..."
$env:PYTHONPATH = "$($PWD.Path)\$ConvTools\gguf-py"
uv run python "$ConvTools/convert_hf_to_gguf.py" $MergedDir --outfile $f16 --outtype f16

# [3/5] Quantisiere via Docker (reines C++-Binary, kein transformers noetig).
Write-Host "[3/5] Quantisiere -> $Quant (Docker) ..."
docker run --rm -v "$($PWD.Path):/work" $Image --quantize "/work/$f16" "/work/$qout" $Quant

# [4/5] Modelfile schreiben.
Write-Host "[4/5] Modelfile schreiben ..."
$system = "Du bist ein geduldiger, freundlicher Lehrer. Antworte auf Deutsch und duze die Lernenden (sage 'du', nicht 'Sie'). Erklaere klar und Schritt fuer Schritt und gib bei Aufgaben ein konkretes, vorgerechnetes Beispiel. Frage am Ende kurz nach, ob es verstanden wurde."
# WICHTIG: explizites TEMPLATE im Ministral-Format. Ollama leitet aus dieser GGUF sonst nur
# "{{ .Prompt }}" ab -> Chat wird nicht mit [INST]/[SYSTEM_PROMPT] gerahmt -> Modell antwortet falsch.
$modelfile = @"
FROM ./$qout
TEMPLATE """{{ if .System }}<s>[SYSTEM_PROMPT]{{ .System }}[/SYSTEM_PROMPT]{{ end }}{{ if .Prompt }}[INST]{{ .Prompt }}[/INST]{{ end }}{{ .Response }}</s>"""
PARAMETER temperature 0.15
PARAMETER stop "</s>"
SYSTEM """$system"""
"@
Set-Content -Path "Modelfile" -Value $modelfile -Encoding utf8

# [5/5] Ollama-Modell anlegen.
Write-Host "[5/5] Ollama-Modell '$ModelName' anlegen ..."
ollama create $ModelName -f Modelfile
Write-Host ""
Write-Host "Fertig. Test:  ollama run $ModelName ""Erklaere mir die Photosynthese fuer die 7. Klasse."""
