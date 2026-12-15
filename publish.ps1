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
    -p:Version=$Version -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -p:EnableCompressionInSingleFile=true `
    -o $winOut --nologo
if ($LASTEXITCODE -ne 0) { throw "CLI publish failed" }

Info "Publishing VocalForge.App WPF Desktop Studio (win-x64)..."
dotnet publish (Join-Path $RepoRoot "VocalForge.App\VocalForge.App.csproj") `
    -c Release -r win-x64 --self-contained true `
    -p:Version=$Version -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -p:EnableCompressionInSingleFile=true `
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
    -p:Version=$Version -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -p:EnableCompressionInSingleFile=true `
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

# Package zips + SHA256SUMS (preserve Unix 0755 executable permissions inside Linux zip)
$winZip = Join-Path $OutDir "VocalForge-v$Version-win-x64.zip"
$linZip = Join-Path $OutDir "VocalForge-v$Version-linux-x64.zip"
if (Test-Path $winZip) { Remove-Item $winZip -Force }
if (Test-Path $linZip) { Remove-Item $linZip -Force }
Compress-Archive -Path "$winOut\*" -DestinationPath $winZip -CompressionLevel Optimal

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::Open($linZip, [System.IO.Compression.ZipArchiveMode]::Create)
try {
    foreach ($f in Get-ChildItem -Path $linOut -File) {
        $entry = [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $f.FullName, $f.Name, [System.IO.Compression.CompressionLevel]::Optimal)
        # Set Unix mode bits: 0100755 (executable) on 'vocal-forge', 0100644 on docs
        $entry.ExternalAttributes = if ($f.Name -eq "vocal-forge") { [int](0x81ED -shl 16) } else { [int](0x81A4 -shl 16) }
    }
} finally {
    $zip.Dispose()
}

# Stamp Central Directory 'version made by' host OS byte = 3 (Unix) so Linux unzip honors 0755 permissions
$zBytes = [System.IO.File]::ReadAllBytes($linZip)
$eocd = -1
for ($i = $zBytes.Length - 22; $i -ge [Math]::Max(0, $zBytes.Length - 65557); $i--) {
    if ($zBytes[$i] -eq 0x50 -and $zBytes[$i+1] -eq 0x4B -and $zBytes[$i+2] -eq 0x05 -and $zBytes[$i+3] -eq 0x06) {
        $eocd = $i; break
    }
}
if ($eocd -ge 0) {
    $cdEntries = [BitConverter]::ToUInt16($zBytes, $eocd + 10)
    $cdOffset  = [BitConverter]::ToUInt32($zBytes, $eocd + 16)
    $pos = [int]$cdOffset
    for ($n = 0; $n -lt $cdEntries -and $pos + 46 -le $eocd; $n++) {
        if ($zBytes[$pos] -eq 0x50 -and $zBytes[$pos+1] -eq 0x4B -and $zBytes[$pos+2] -eq 0x01 -and $zBytes[$pos+3] -eq 0x02) {
            $zBytes[$pos + 5] = 0x03  # Unix host OS
            $nameLen = [BitConverter]::ToUInt16($zBytes, $pos + 28)
            $extraLen = [BitConverter]::ToUInt16($zBytes, $pos + 30)
            $commentLen = [BitConverter]::ToUInt16($zBytes, $pos + 32)
            $pos += 46 + $nameLen + $extraLen + $commentLen
        } else { break }
    }
    [System.IO.File]::WriteAllBytes($linZip, $zBytes)
}

$artifacts = @($winZip, $linZip)
$setupExe = Join-Path $OutDir "VocalForge-Setup-v$Version-win-x64.exe"
if (Test-Path $setupExe) { $artifacts += $setupExe }
$sums = foreach ($art in $artifacts) {
    $h = (Get-FileHash -Path $art -Algorithm SHA256).Hash.ToLowerInvariant()
    "$h  $(Split-Path -Leaf $art)"
}
Set-Content -Path (Join-Path $OutDir "SHA256SUMS.txt") -Value $sums -Encoding ASCII

Ok "Published Vocal Forge v$Version -> $OutDir"
Get-ChildItem $winOut | Select-Object Name, Length | Format-Table -AutoSize
Get-Content (Join-Path $OutDir "SHA256SUMS.txt")
