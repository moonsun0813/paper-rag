
$env:OPENAI_BASE_URL = "https://api.anthropic.com/v1/"
$env:LLM_MODEL       = "claude-haiku-5-5"
$env:HF_HUB_OFFLINE  = "1"

$key = (Get-Clipboard).Trim()
if ($key -notlike "sk-ant-*") {
    Write-Host "Clipboard does not contain a Claude API key. Copy it from Console and run again." -ForegroundColor Red
    return
}
$env:OPENAI_API_KEY = $key
Set-Clipboard -Value " "

Write-Host "OK: model = $env:LLM_MODEL, key starts with $($key.Substring(0, 10))" -ForegroundColor Green