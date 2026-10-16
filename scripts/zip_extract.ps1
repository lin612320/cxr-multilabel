# zip_extract.ps1 - extract files from a zip whose central directory is missing/partial
# (sequential local-header walk; no System.IO.Compression.ZipFile needed)
# ASCII-only source on purpose: Windows PowerShell 5.1 reads BOM-less UTF-8 as ANSI.
#
# Usage:
#   powershell -File scripts\zip_extract.ps1 -Index <csv> -List
#   powershell -File scripts\zip_extract.ps1 -Index <csv> -Name cxr_first/test.csv -Dest out
#   powershell -File scripts\zip_extract.ps1 -Index <csv> -Match 'cxr_first/test/.+\.jpg$' -Dest out -StripRoot cxr_first
#   powershell -File scripts\zip_extract.ps1 -Index <csv> -All -Dest out -StripRoot cxr_first -Sequential
param(
    [string]$Zip = 'D:\cxr_first-1415ebddd687.zip.qkdownloading',
    [string]$Index,
    [string[]]$Name,
    [string]$Match,
    [string]$Dest,
    [string]$StripRoot,
    [switch]$All,
    [switch]$List,
    [switch]$Sequential
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $Index) { $Index = Join-Path $root 'data_probe\zip_index.csv' }

$idx = Import-Csv -Path $Index -Encoding UTF8

# ---------- select ----------
if ($List) {
    $idx | Select-Object -First 40 Offset, Name, Method, Csize | Format-Table -AutoSize
    Write-Host ("index rows = {0}" -f $idx.Count)
    return
}

$sel = $null
if ($Name) {
    $set = @{}
    foreach ($n in $Name) { $set[$n] = $true }
    $sel = $idx | Where-Object { $set.ContainsKey($_.Name) }
} elseif ($Match) {
    $sel = $idx | Where-Object { $_.Name -match $Match }
} elseif ($All) {
    $sel = $idx
} else {
    throw 'specify -Name, -Match, -All, or -List'
}

$sel = @($sel | Sort-Object { [int64]$_.Offset })
Write-Host ("selected {0} entries" -f $sel.Count)
if ($sel.Count -eq 0) { return }

if (-not $Dest) { $Dest = Join-Path $root 'data_probe\out' }
New-Item -ItemType Directory -Force -Path $Dest | Out-Null

function Get-RelPath {
    param([string]$FullName, [string]$Strip)
    $p = $FullName
    if ($Strip -and $p.StartsWith($Strip + '/')) { $p = $p.Substring($Strip.Length + 1) }
    return ($p -replace '/', '\')
}

function Write-Entry {
    param([System.IO.FileStream]$In, [pscustomobject]$Entry, [string]$FilePath)
    $csize = [int]$Entry.Csize
    if ($csize -le 0) {
        New-Item -ItemType Directory -Force -Path $FilePath | Out-Null
        return
    }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $FilePath) | Out-Null

    if ([int]$Entry.Method -eq 0) {
        $outFs = [System.IO.File]::Create($FilePath)
        try {
            $buf = [byte[]]::new(1MB)
            $left = [int64]$csize
            while ($left -gt 0) {
                $want = [int][Math]::Min([int64]$buf.Length, $left)
                $r = $In.Read($buf, 0, $want)
                if ($r -le 0) { throw "unexpected EOF in $($Entry.Name)" }
                $outFs.Write($buf, 0, $r)
                $left -= $r
            }
        } finally { $outFs.Close() }
    } elseif ([int]$Entry.Method -eq 8) {
        # .NET Framework 4.8 has no SubReadStream -> slurp the raw deflate block, then inflate.
        # entry sizes here are a few MB at most, so this is safe.
        $raw = [byte[]]::new($csize)
        $tot = 0
        while ($tot -lt $csize) {
            $r = $In.Read($raw, $tot, $csize - $tot)
            if ($r -le 0) { throw "unexpected EOF in $($Entry.Name)" }
            $tot += $r
        }
        $ms = New-Object System.IO.MemoryStream(, $raw)
        $lim = New-Object System.IO.Compression.DeflateStream($ms, [System.IO.Compression.CompressionMode]::Decompress)
        $outFs = [System.IO.File]::Create($FilePath)
        try { $lim.CopyTo($outFs) } finally { $outFs.Close(); $lim.Close(); $ms.Close() }
    } else {
        throw "unsupported method $($Entry.Method) for $($Entry.Name)"
    }
}

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$done = 0

if ($Sequential) {
    # single forward pass; fastest for bulk extraction
    $fs = [System.IO.File]::Open($Zip, 'Open', 'Read', 'ReadWrite')
    try {
        foreach ($e in $sel) {
            $fs.Position = [int64]$e.Offset + 30 + [System.Text.Encoding]::UTF8.GetByteCount($e.Name) + 0
            # local header filename length is not stored in the csv; recompute header size
            # header = 30 + nlen + elen ; elen varies, so re-read it
            $fs.Position = [int64]$e.Offset
            $hdr = [byte[]]::new(30)
            $null = $fs.Read($hdr, 0, 30)
            $nlen = [BitConverter]::ToUInt16($hdr, 26)
            $elen = [BitConverter]::ToUInt16($hdr, 28)
            $fs.Position = [int64]$e.Offset + 30 + $nlen + $elen
            $rel = Get-RelPath -FullName $e.Name -Strip $StripRoot
            Write-Entry -In $fs -Entry $e -FilePath (Join-Path $Dest $rel)
            $done++
            if ($done % 500 -eq 0) {
                Write-Host ("  {0}/{1}  {2:N1}s" -f $done, $sel.Count, $sw.Elapsed.TotalSeconds)
            }
        }
    } finally { $fs.Close() }
} else {
    $fs = [System.IO.File]::Open($Zip, 'Open', 'Read', 'ReadWrite')
    try {
        foreach ($e in $sel) {
            $fs.Position = [int64]$e.Offset
            $hdr = [byte[]]::new(30)
            $null = $fs.Read($hdr, 0, 30)
            $nlen = [BitConverter]::ToUInt16($hdr, 26)
            $elen = [BitConverter]::ToUInt16($hdr, 28)
            $fs.Position = [int64]$e.Offset + 30 + $nlen + $elen
            $rel = Get-RelPath -FullName $e.Name -Strip $StripRoot
            Write-Entry -In $fs -Entry $e -FilePath (Join-Path $Dest $rel)
            $done++
        }
    } finally { $fs.Close() }
}

Write-Host ("extracted {0} entries -> {1}  ({2:N1}s)" -f $done, $Dest, $sw.Elapsed.TotalSeconds)
