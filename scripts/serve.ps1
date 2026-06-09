# Startet den transformers-Inferenz-Server (serve_model.py) + die Chat-UI (chat_ui.py)
# und oeffnet den Browser. Das ist der WORKING-Pfad fuer den deutschen Lehrer
# (umgeht die Ollama-GGUF-Tokenizer-Luecke).
#
#   .\scripts\serve.ps1        (vom Projekt-Root ausfuehren)
#
# serve_model laeuft in einem eigenen Fenster (zeigt Modell-Logs); die UI laeuft hier.
# Stoppen: Strg+C hier + das serve_model-Fenster schliessen.

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent   # Projekt-Root (scripts/ liegt darunter)

Write-Host "[1/3] Starte Inferenz-Server (serve_model.py, laedt Modell ~30-60s) ..."
Start-Process -FilePath "uv" -ArgumentList "run","python","-u","$PSScriptRoot\serve_model.py" `
    -WorkingDirectory $root -WindowStyle Normal

Write-Host "[2/3] Warte, bis das Modell geladen ist ..."
$ready = $false
for ($i = 0; $i -lt 120; $i++) {
    try { Invoke-RestMethod http://localhost:11435/api/tags -TimeoutSec 3 | Out-Null; $ready = $true; break }
    catch { Start-Sleep -Seconds 3 }
}
if (-not $ready) { throw "serve_model wurde nicht rechtzeitig bereit (siehe das serve_model-Fenster)." }

Write-Host "[3/3] Server bereit. Starte Chat-UI -> http://localhost:8765/"
$env:OLLAMA_HOST = "http://localhost:11435"
Start-Process "http://localhost:8765/"
Push-Location $root
try { uv run python -u "$PSScriptRoot\chat_ui.py" } finally { Pop-Location }
