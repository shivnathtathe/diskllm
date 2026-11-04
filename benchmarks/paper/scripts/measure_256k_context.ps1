param(
    [ValidateSet("stock", "diskllm")]
    [string]$Mode,

    [string]$ModelPath = "<USER_HOME>\.ollama\models\blobs\sha256-63c9be0cc3d5d7b0377161064a74c82b1a5a6ee9ba4a9a3cf034293d6dd09282",

    [int]$Port,
    [int]$Context = 262144,
    [int]$PromptRepeats = 110000,
    [int]$MaxTokens = 1,
    [int]$StartupTimeoutSec = 300,
    [int]$RequestTimeoutSec = 7200,
    [int]$SampleMs = 500,
    [switch]$LoadOnly
)

$ErrorActionPreference = "Stop"

Add-Type -AssemblyName System.Net.Http

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Bin = Join-Path $Root "llama.cpp\build\bin\llama-server.exe"
$Model = $ModelPath
$KvPath = "<USER_HOME>\Desktop\kv_cache"

function Quote-Arg([string]$Arg) {
    if ($Arg -notmatch '[\s"]') {
        return $Arg
    }
    return '"' + ($Arg -replace '"', '\"') + '"'
}

function Add-Sample($Samples, [System.Diagnostics.Process]$Proc, [string]$Phase) {
    if ($Proc.HasExited) {
        return
    }

    $Proc.Refresh()
    $Samples.Add([pscustomobject]@{
        Time = Get-Date
        Phase = $Phase
        WorkingSet = $Proc.WorkingSet64
        PrivateMemory = $Proc.PrivateMemorySize64
        Cpu = $Proc.TotalProcessorTime.TotalSeconds
    }) | Out-Null
}

if (-not (Test-Path -LiteralPath $Bin)) {
    throw "Missing llama-server binary: $Bin"
}

if (-not (Test-Path -LiteralPath $Model)) {
    throw "Missing model blob: $Model"
}

if ($Mode -eq "diskllm" -and -not (Test-Path -LiteralPath $KvPath)) {
    New-Item -ItemType Directory -Path $KvPath | Out-Null
}

$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$Prefix = "lfm-$Mode-256k-large-$Stamp"
$StdoutPath = Join-Path $Root "$Prefix.stdout.log"
$StderrPath = Join-Path $Root "$Prefix.stderr.log"
$SamplesPath = Join-Path $Root "$Prefix.samples.csv"

$ArgsList = @(
    "-m", $Model,
    "-ngl", "0",
    "-c", [string]$Context,
    "--host", "0.0.0.0",
    "--port", [string]$Port,
    "--no-repack"
)

if ($Mode -eq "diskllm") {
    $ArgsList += @(
        "--kv-backend", "ssd",
        "--kv-path", $KvPath,
        "--kv-window", "2048"
    )
}

$Psi = New-Object System.Diagnostics.ProcessStartInfo
$Psi.FileName = $Bin
$Psi.Arguments = ($ArgsList | ForEach-Object { Quote-Arg $_ }) -join " "
$Psi.UseShellExecute = $false
$Psi.CreateNoWindow = $true
$Psi.RedirectStandardOutput = $true
$Psi.RedirectStandardError = $true

$Proc = New-Object System.Diagnostics.Process
$Proc.StartInfo = $Psi

$Samples = New-Object 'System.Collections.Generic.List[object]'
$Loaded = $false
$ExitedBeforeRequest = $false
$RequestOk = $false
$RequestError = $null
$RequestElapsed = $null
$ResponseText = $null
$StatusCode = $null

try {
    $Proc.Start() | Out-Null
    $StdoutTask = $Proc.StandardOutput.ReadToEndAsync()
    $StderrTask = $Proc.StandardError.ReadToEndAsync()

    $StartupDeadline = (Get-Date).AddSeconds($StartupTimeoutSec)
    while ((Get-Date) -lt $StartupDeadline) {
        Add-Sample $Samples $Proc "load"

        if ($Proc.HasExited) {
            $ExitedBeforeRequest = $true
            break
        }

        try {
            $Health = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$($Port)/health" -TimeoutSec 2
            if ($Health.Content -match "ok") {
                $Loaded = $true
                break
            }
        }
        catch {
        }

        Start-Sleep -Milliseconds $SampleMs
    }

    if ($Loaded -and -not $LoadOnly) {
        $Filler = " a" * $PromptRepeats
        $Prompt = $Filler + "`n`nQuestion: do you know what MCP server is?`nthe model context protocol by Anthropic`nAnswer briefly."
        $BodyObject = @{
            model = "diskllm"
            messages = @(@{ role = "user"; content = $Prompt })
            max_tokens = $MaxTokens
            stream = $false
            thinking_budget_tokens = 0
        }
        $Body = $BodyObject | ConvertTo-Json -Depth 8 -Compress

        $HttpClient = New-Object System.Net.Http.HttpClient
        $HttpClient.Timeout = [TimeSpan]::FromSeconds($RequestTimeoutSec)
        $Content = New-Object System.Net.Http.StringContent($Body, [System.Text.Encoding]::UTF8, "application/json")

        $Start = Get-Date
        $PostTask = $HttpClient.PostAsync("http://127.0.0.1:$($Port)/v1/chat/completions", $Content)
        while (-not $PostTask.IsCompleted) {
            Add-Sample $Samples $Proc "request"
            if ($Proc.HasExited) {
                break
            }
            Start-Sleep -Milliseconds $SampleMs
        }

        $RequestElapsed = ((Get-Date) - $Start).TotalSeconds

        if ($PostTask.IsCompleted) {
            try {
                $Response = $PostTask.GetAwaiter().GetResult()
                $StatusCode = [int]$Response.StatusCode
                $ResponseText = $Response.Content.ReadAsStringAsync().GetAwaiter().GetResult()
                $RequestOk = $Response.IsSuccessStatusCode
            }
            catch {
                $RequestError = $_.Exception.Message
            }
        }
        else {
            $RequestError = "server process exited before response completed"
        }
    }
}
catch {
    $RequestError = $_.Exception.Message
}
finally {
    Add-Sample $Samples $Proc "final"

    if (-not $Proc.HasExited) {
        $Proc.Kill()
        $Proc.WaitForExit(10000) | Out-Null
    }

    $StdoutText = $StdoutTask.GetAwaiter().GetResult()
    $StderrText = $StderrTask.GetAwaiter().GetResult()
    [System.IO.File]::WriteAllText($StdoutPath, $StdoutText)
    [System.IO.File]::WriteAllText($StderrPath, $StderrText)

    if ($Samples.Count -gt 0) {
        $Samples | Export-Csv -NoTypeInformation -Path $SamplesPath
    }
}

$PeakWs = $null
$PeakPrivate = $null
$LoadPeakWs = $null
$LoadPeakPrivate = $null
$RequestPeakWs = $null
$RequestPeakPrivate = $null

if ($Samples.Count -gt 0) {
    $PeakWs = ($Samples | Measure-Object -Property WorkingSet -Maximum).Maximum
    $PeakPrivate = ($Samples | Measure-Object -Property PrivateMemory -Maximum).Maximum
    $LoadSamples = @($Samples | Where-Object { $_.Phase -eq "load" })
    $RequestSamples = @($Samples | Where-Object { $_.Phase -eq "request" })
    if ($LoadSamples.Count -gt 0) {
        $LoadPeakWs = ($LoadSamples | Measure-Object -Property WorkingSet -Maximum).Maximum
        $LoadPeakPrivate = ($LoadSamples | Measure-Object -Property PrivateMemory -Maximum).Maximum
    }
    if ($RequestSamples.Count -gt 0) {
        $RequestPeakWs = ($RequestSamples | Measure-Object -Property WorkingSet -Maximum).Maximum
        $RequestPeakPrivate = ($RequestSamples | Measure-Object -Property PrivateMemory -Maximum).Maximum
    }
}

$FinishReason = $null
$ContentLength = $null
$ContentPreview = $null
if ($ResponseText) {
    try {
        $ResponseJson = $ResponseText | ConvertFrom-Json
        $FinishReason = $ResponseJson.choices[0].finish_reason
        $Content = [string]$ResponseJson.choices[0].message.content
        $ContentLength = $Content.Length
        $ContentPreview = $Content.Substring(0, [Math]::Min(200, $Content.Length)).Replace("`r", " ").Replace("`n", " ")
    }
    catch {
        $ContentLength = $ResponseText.Length
        $ContentPreview = $ResponseText.Substring(0, [Math]::Min(200, $ResponseText.Length)).Replace("`r", " ").Replace("`n", " ")
    }
}

$TimingLines = @($StderrText -split "`r?`n" | Where-Object { $_ -match "print_timing|projected to use|n_ctx_seq|new slot|model loaded|error|failed|out of memory|alloc" } | Select-Object -Last 40)

"MODE=$Mode"
"PID=$($Proc.Id)"
"PORT=$Port"
"ARGS=$($Psi.Arguments)"
"CONTEXT=$Context"
"PROMPT_REPEATS=$PromptRepeats"
"MAX_TOKENS=$MaxTokens"
"LOAD_ONLY=$([bool]$LoadOnly)"
"LOADED=$Loaded"
"EXITED_BEFORE_REQUEST=$ExitedBeforeRequest"
"REQUEST_OK=$RequestOk"
if ($StatusCode -ne $null) { "STATUS_CODE=$StatusCode" }
if ($RequestError) { "REQUEST_ERROR=$RequestError" }
if ($RequestElapsed -ne $null) { "REQUEST_ELAPSED_S=$([Math]::Round($RequestElapsed, 2))" }
"SAMPLES=$($Samples.Count)"
if ($PeakWs -ne $null) { "PEAK_WS_MB=$([Math]::Round($PeakWs / 1MB, 2))" }
if ($PeakPrivate -ne $null) { "PEAK_PRIVATE_MB=$([Math]::Round($PeakPrivate / 1MB, 2))" }
if ($LoadPeakWs -ne $null) { "LOAD_PEAK_WS_MB=$([Math]::Round($LoadPeakWs / 1MB, 2))" }
if ($LoadPeakPrivate -ne $null) { "LOAD_PEAK_PRIVATE_MB=$([Math]::Round($LoadPeakPrivate / 1MB, 2))" }
if ($RequestPeakWs -ne $null) { "REQUEST_PEAK_WS_MB=$([Math]::Round($RequestPeakWs / 1MB, 2))" }
if ($RequestPeakPrivate -ne $null) { "REQUEST_PEAK_PRIVATE_MB=$([Math]::Round($RequestPeakPrivate / 1MB, 2))" }
if ($FinishReason) { "FINISH_REASON=$FinishReason" }
if ($ContentLength -ne $null) { "CONTENT_LEN=$ContentLength" }
if ($ContentPreview) { "CONTENT_PREVIEW=$ContentPreview" }
"STDOUT=$StdoutPath"
"STDERR=$StderrPath"
"SAMPLES_CSV=$SamplesPath"
"TIMING_START"
$TimingLines
"TIMING_END"
