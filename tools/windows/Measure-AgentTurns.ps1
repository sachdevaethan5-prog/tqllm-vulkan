# Times agent-like turns against a running tqserve: one base request, then follow-ups that each add the
# previous reply and a slice of tool output (about 750 tokens per turn), the way a coding agent grows a conversation.
# Example: .\Measure-AgentTurns.ps1 -Request base.json -ToolOutput some-log.txt -Turns 4
# -Request is an OpenAI chat request body (JSON with a messages array). -ToolOutput is any text file of 12K+ characters.
param(
    [Parameter(Mandatory = $true)][string]$Request,
    [Parameter(Mandatory = $true)][string]$ToolOutput,
    [int]$Turns = 4,
    [int]$Port = 18081,
    [string]$Model = 'qwen4-35b-a3b',
    [int]$ChunkChars = 2400
)

$ErrorActionPreference = 'Stop'
$req = Get-Content $Request -Raw | ConvertFrom-Json
$msgs = [System.Collections.ArrayList]@($req.messages)
$tool = Get-Content $ToolOutput -Raw
if ($tool.Length -lt $ChunkChars * ($Turns + 1)) { throw "$ToolOutput is too short for $Turns turns." }

function Send-Turn([string]$label) {
    $body = @{
        model = $Model; max_tokens = 60; temperature = 0; messages = $msgs
        chat_template_kwargs = @{ enable_thinking = $false }
    } | ConvertTo-Json -Depth 10
    $t = Measure-Command {
        $script:reply = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/chat/completions" -Method Post `
            -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 900
    }
    "{0}: {1:N2} s" -f $label, $t.TotalSeconds
}

Send-Turn 'base'
foreach ($n in 1..$Turns) {
    [void]$msgs.Add(@{ role = 'assistant'; content = $script:reply.choices[0].message.content })
    [void]$msgs.Add(@{ role = 'user'; content = "Tool output $n`n" + $tool.Substring($ChunkChars * $n, $ChunkChars) })
    Send-Turn "turn $n"
}

# With TQLLM_DEBUG=profile the server logs the prompt time of each request.
$log = Join-Path $env:LOCALAPPDATA 'tqllm\logs\tqserve-stderr.log'
if (Test-Path $log) { Get-Content $log -Tail ($Turns * 2 + 4) | Select-String 'prompt [0-9]+ tokens' }
