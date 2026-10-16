# probe_zip.ps1 - parse local file headers of an INCOMPLETE zip (sequential, no central directory needed)
# NOTE: keep this file ASCII-only. Windows PowerShell 5.1 reads BOM-less UTF-8 as ANSI and mangles CN paths.
#
# Usage:
#   powershell -File scripts\probe_zip.ps1                       # scan 400 entries, export 6 sample jpgs
#   powershell -File scripts\probe_zip.ps1 -Full                 # scan all entries up to EOF of partial file
#   powershell -File scripts\probe_zip.ps1 -Full -MaxEntries 0   # 0 = unlimited
param(
    [string]$Zip,
    [string]$Out,
    [switch]$Full,
    [int]$MaxEntries = 400,
    [int]$SampleCount = 6
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $Zip) { $Zip = 'D:\cxr_first-1415ebddd687.zip.qkdownloading' }
if (-not $Out) { $Out = Join-Path $root 'data_probe' }

New-Item -ItemType Directory -Force -Path $Out | Out-Null
$sampleDir = Join-Path $Out 'samples'
New-Item -ItemType Directory -Force -Path $sampleDir | Out-Null

function Read-LocalHeader {
    param([string]$Path, [long]$Offset)
    $fs = [System.IO.File]::Open($Path, [System.IO.FileMode]::Open,
                                 [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
    try {
        if ($fs.Length - $Offset -lt 30) { return $null }
        $br = New-Object System.IO.BinaryReader($fs)
        $fs.Position = $Offset
        if ($br.ReadUInt32() -ne 0x04034b50) { return $null }
        $null = $br.ReadUInt16()
        $flags  = $br.ReadUInt16()
        $method = $br.ReadUInt16()
        $null = $br.ReadUInt16()
        $null = $br.ReadUInt16()
        $null = $br.ReadUInt32()
        $csize  = $br.ReadUInt32()
        $usize  = $br.ReadUInt32()
        $nlen   = $br.ReadUInt16()
        $elen   = $br.ReadUInt16()
        $name   = [System.Text.Encoding]::UTF8.GetString($br.ReadBytes($nlen))
        $dataStart = $Offset + 30 + $nlen + $elen
        return [pscustomobject]@{
            Offset    = $Offset
            Name      = $name
            Method    = $method
            Flags     = $flags
            Csize     = [int64]$csize
            Usize     = [int64]$usize
            DataStart = $dataStart
            NextPos   = $dataStart + [int64]$csize
        }
    } finally { $fs.Close() }
}

function Extract-Entry {
    param([string]$Path, [pscustomobject]$Entry, [string]$Dest)
    $csize = [int]$Entry.Csize
    $fs = [System.IO.File]::Open($Path, [System.IO.FileMode]::Open,
                                 [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
    try {
        $fs.Position = $Entry.DataStart
        $raw = [byte[]]::new($csize)
        $tot = 0
        while ($tot -lt $csize) {
            $r = $fs.Read($raw, $tot, $csize - $tot)
            if ($r -le 0) { break }
            $tot += $r
        }
    } finally { $fs.Close() }

    if ($Entry.Method -eq 0) {
        [System.IO.File]::WriteAllBytes($Dest, $raw)
    } elseif ($Entry.Method -eq 8) {
        $ms  = New-Object System.IO.MemoryStream(, $raw)
        $ds  = New-Object System.IO.Compression.DeflateStream($ms, [System.IO.Compression.CompressionMode]::Decompress)
        $out = [System.IO.File]::Create($Dest)
        $ds.CopyTo($out)
        $out.Close(); $ds.Close(); $ms.Close()
    } else {
        throw "unsupported compression method $($Entry.Method) for $($Entry.Name)"
    }
}

# ---------- 1. sequential scan of local headers ----------
$fsLen = (Get-Item $Zip).Length
$limit = if ($Full) { if ($MaxEntries -le 0) { [int]::MaxValue } else { $MaxEntries } } else { $MaxEntries }
$pos = [long]0
$n   = 0
$entries = New-Object System.Collections.Generic.List[object]

while ($pos -lt $fsLen - 30 -and $n -lt $limit) {
    $e = Read-LocalHeader -Path $Zip -Offset $pos
    if ($null -eq $e) { Write-Host "SCAN STOP at offset $pos (no valid header = tail of partial download)"; break }
    $entries.Add($e)
    $pos = $e.NextPos
    $n++
}

Write-Host ("scan: {0} entries, covered {1:N3} GB / {2:N3} GB" -f $entries.Count, ($pos/1GB), ($fsLen/1GB))

# ---------- 2. sample extraction ----------
$taken = 0
foreach ($j in ($entries | Where-Object { $_.Name -match '\.(jpg|jpeg|png)$' })) {
    if ($taken -ge $SampleCount) { break }
    $safe = ($j.Name -replace '^cxr_first/', '' -replace '[\\/]', '__')
    $dest = Join-Path $sampleDir $safe
    Extract-Entry -Path $Zip -Entry $j -Dest $dest
    Write-Host ("sample -> {0} (method={1}, {2} bytes)" -f $safe, $j.Method, (Get-Item $dest).Length)
    $taken++
}

# ---------- 3. index csv ----------
$csv = Join-Path $Out 'zip_index.csv'
$entries | Select-Object Offset, Name, Method, Flags, Csize, Usize |
    Export-Csv -Path $csv -NoTypeInformation -Encoding UTF8
Write-Host "index -> $csv"

# ---------- 4. structure summary ----------
$rows = foreach ($e in $entries) {
    $p = $e.Name -split '/'
    [pscustomobject]@{
        Split   = if ($p.Count -gt 1) { $p[1] } else { '' }
        Subject = if ($p.Count -gt 2 -and $p[2] -like 'subject_*') { $p[2] } else { '' }
        Study   = if ($p.Count -gt 3 -and $p[3] -like 'study_*')   { $p[3] } else { '' }
        Ext     = [System.IO.Path]::GetExtension($e.Name)
        Method  = $e.Method
    }
}

Write-Host ''
Write-Host '--- top-level dirs ---'
$entries | Where-Object { $_.Name -match '^cxr_first/[^/]+/$' } |
    Select-Object Name, Method | Format-Table -AutoSize | Out-String | Write-Host

Write-Host '--- split distribution (non-empty) ---'
$rows | Where-Object { $_.Split } | Group-Object Split | Select-Object Name, Count |
    Format-Table -AutoSize | Out-String | Write-Host

Write-Host '--- extension distribution ---'
$rows | Group-Object Ext | Sort-Object Count -Descending | Select-Object Name, Count |
    Format-Table -AutoSize | Out-String | Write-Host

Write-Host '--- compression method ---'
$rows | Group-Object Method | Select-Object Name, Count | Format-Table -AutoSize | Out-String | Write-Host

$subj = @($rows | Where-Object { $_.Subject } | Select-Object -ExpandProperty Subject -Unique)
$stud = @($rows | Where-Object { $_.Study }   | Select-Object -ExpandProperty Study   -Unique)
$pics = @($entries | Where-Object { $_.Name -match '\.(jpg|jpeg|png)$' })
Write-Host ("subjects={0}  studies={1}  images={2}" -f $subj.Count, $stud.Count, $pics.Count)
if ($stud.Count -gt 0) {
    Write-Host ("images/study = {0:N2}" -f ($pics.Count / $stud.Count))
    Write-Host ("studies/subject: max = {0}" -f (($rows | Where-Object { $_.Study } | Group-Object Subject |
        ForEach-Object { ($_.Group | Select-Object -ExpandProperty Study -Unique).Count } | Measure-Object -Maximum).Maximum))
}
