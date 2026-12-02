# Downloads pinned Windows CUDA binaries and a 4-bit model into ignored folders.
# Run from PowerShell 7.4+; roughly 3.2 GB of downloads are required.
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$bundleRoot = Join-Path $projectRoot 'vendor\llama-b12602'
$archiveRoot = Join-Path $bundleRoot 'archives'
$modelRoot = Join-Path $projectRoot 'models\qwen3-4b-instruct-2507'
New-Item -ItemType Directory -Force -Path $archiveRoot, $modelRoot | Out-Null

function Receive-CheckedFile {
    param(
        [string]$Uri,
        [string]$Path,
        [long]$ExpectedBytes,
        [string]$Sha256
    )
    if ((Test-Path -LiteralPath $Path) -and (Get-Item -LiteralPath $Path).Length -eq $ExpectedBytes) {
        $actualHash = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actualHash -eq $Sha256) {
            Write-Host "Verified existing file: $Path"
            return
        }
        throw "Existing file has the expected size but the wrong SHA-256: $Path"
    }
    Write-Host "Downloading $Uri"
    $stalledAttempts = 0
    for ($attempt = 1; $attempt -le 20; $attempt++) {
        $before = if (Test-Path -LiteralPath $Path) { (Get-Item -LiteralPath $Path).Length } else { 0 }
        try {
            Invoke-WebRequest -Uri $Uri -OutFile $Path -Resume -MaximumRetryCount 2 -RetryIntervalSec 3 -TimeoutSec 900
            break
        } catch {
            $after = if (Test-Path -LiteralPath $Path) { (Get-Item -LiteralPath $Path).Length } else { 0 }
            Write-Warning "Download attempt $attempt interrupted at $after / $ExpectedBytes bytes: $($_.Exception.Message)"
            $stalledAttempts = if ($after -gt $before) { 0 } else { $stalledAttempts + 1 }
            if ($attempt -eq 20 -or $stalledAttempts -ge 3) { throw }
            Start-Sleep -Seconds 2
        }
    }
    $actualBytes = (Get-Item -LiteralPath $Path).Length
    if ($actualBytes -ne $ExpectedBytes) {
        throw "Download size mismatch for ${Path}: $actualBytes bytes, expected $ExpectedBytes"
    }
    $actualHash = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $Sha256) {
        throw "SHA-256 mismatch for ${Path}: $actualHash"
    }
    Write-Host "Verified: $Path"
}

$serverZip = Join-Path $archiveRoot 'llama-b12602-bin-win-cuda-13.5-x64.zip'
$runtimeZip = Join-Path $archiveRoot 'cudart-llama-bin-win-cuda-13.5-x64.zip'
$modelFile = Join-Path $modelRoot 'Qwen3-4B-Instruct-2507-Q4_K_M.gguf'

Receive-CheckedFile `
    -Uri 'https://github.com/ggml-org/llama.cpp/releases/download/b12602/llama-b12602-bin-win-cuda-13.5-x64.zip' `
    -Path $serverZip -ExpectedBytes 225604827 `
    -Sha256 'ec36e9165736a91df9a24ef40deb4bae07f783728192cf81de6af02ba61c7917'
Receive-CheckedFile `
    -Uri 'https://github.com/ggml-org/llama.cpp/releases/download/b12602/cudart-llama-bin-win-cuda-13.5-x64.zip' `
    -Path $runtimeZip -ExpectedBytes 426314199 `
    -Sha256 'c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba'
Receive-CheckedFile `
    -Uri 'https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf' `
    -Path $modelFile -ExpectedBytes 2497281120 `
    -Sha256 '3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597'

$serverRoot = Join-Path $bundleRoot 'bin'
New-Item -ItemType Directory -Force -Path $serverRoot | Out-Null
Expand-Archive -LiteralPath $serverZip -DestinationPath $serverRoot -Force
Expand-Archive -LiteralPath $runtimeZip -DestinationPath $serverRoot -Force
Write-Host "Model: $modelFile"
Write-Host "Server directory: $serverRoot"
