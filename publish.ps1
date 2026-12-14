#Requires -Version 5.1
# Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-VocalForge-Commercial
<#
.SYNOPSIS
    Publishes self-contained single-file Vocal Forge CLI & Windows WPF Desktop Studio builds + SHA256SUMS.txt.
#>
[CmdletBinding()]
param(
    [string]$Version = "0.3.0",
    [string]$OutRoot = "dist"
)

$ErrorActionPreference = "Stop"
$RepoRoot = $PSScriptRoot
$OutDir = Join-Path $RepoRoot $OutRoot

function Info($m) { Write-Host "[vocal-forge-publish] $m" -ForegroundColor Cyan }
function Ok($m)   { Write-Host "[vocal-forge-publish] $m" -ForegroundColor Green }

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# 1. Windows CLI + WPF Desktop Studio (win-x64)
$winOut = Join-Path $OutDir "win-x64"
if (Test-Path $winOut) { Remove-Item $winOut -Recurse -Force }
Info "Publishing VocalForge.Core CLI (win-x64)..."
dotnet publish (Join-Path $RepoRoot "VocalForge.Core\VocalForge.Core.csproj") `
    -c Release -r win-x64 --self-contained true `
    -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -p:EnableCompressionInSingleFile=true `
    -o $winOut --nologo
if ($LASTEXITCODE -ne 0) { throw "CLI publish failed" }

Info "Publishing VocalForge.App WPF Desktop Studio (win-x64)..."
dotnet publish (Join-Path $RepoRoot "VocalForge.App\VocalForge.App.csproj") `
    -c Release -r win-x64 --self-contained true `
    -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -p:EnableCompressionInSingleFile=true `
    -o $winOut --nologo
if ($LASTEXITCODE -ne 0) { throw "WPF publish failed" }

# Clean extra runtimeconfig/pdb/deps files so win-x64 has clean single-file EXEs + legal docs
Get-ChildItem -Path $winOut -Include "*.pdb","*.runtimeconfig.json","*.deps.json" -Recurse -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue

# 2. Linux CLI + Headless Web Studio (linux-x64)
$linOut = Join-Path $OutDir "linux-x64"
if (Test-Path $linOut) { Remove-Item $linOut -Recurse -Force }
Info "Publishing VocalForge.Core CLI (linux-x64)..."
dotnet publish (Join-Path $RepoRoot "VocalForge.Core\VocalForge.Core.csproj") `
    -c Release -r linux-x64 --self-contained true `
    -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -p:EnableCompressionInSingleFile=true `
    -o $linOut --nologo
if ($LASTEXITCODE -ne 0) { throw "Linux CLI publish failed" }
Get-ChildItem -Path $linOut -Include "*.pdb","*.runtimeconfig.json","*.deps.json" -Recurse -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue

# Copy authoritative docs & licenses into both distribution bundles
foreach ($doc in @("README.md", "LICENSE", "NOTICE", "COMMERCIAL_LICENSE.md", "RESELL_COMMERCIAL_LICENSE.md", "SECURITY.md")) {
    $src = Join-Path $RepoRoot $doc
    if (Test-Path $src) {
        Copy-Item $src $winOut -Force
        Copy-Item $src $linOut -Force
    }
}

# Package zips + SHA256SUMS
$winZip = Join-Path $OutDir "VocalForge-v$Version-win-x64.zip"
$linZip = Join-Path $OutDir "VocalForge-v$Version-linux-x64.zip"
if (Test-Path $winZip) { Remove-Item $winZip -Force }
if (Test-Path $linZip) { Remove-Item $linZip -Force }
Compress-Archive -Path "$winOut\*" -DestinationPath $winZip -CompressionLevel Optimal
Compress-Archive -Path "$linOut\*" -DestinationPath $linZip -CompressionLevel Optimal

$sums = foreach ($art in @($winZip, $linZip)) {
    $h = (Get-FileHash -Path $art -Algorithm SHA256).Hash.ToLowerInvariant()
    "$h  $(Split-Path -Leaf $art)"
}
Set-Content -Path (Join-Path $OutDir "SHA256SUMS.txt") -Value $sums -Encoding ASCII

Ok "Published Vocal Forge v$Version -> $OutDir"
Get-ChildItem $winOut | Select-Object Name, Length | Format-Table -AutoSize
Get-Content (Join-Path $OutDir "SHA256SUMS.txt")
