# Build one paper in the RLJ template: markdown -> paper/latex/main.tex -> main.pdf.
#   powershell -File independent\tools\build_rlj.ps1 <paper folder> [-Python <python.exe>] [-Tectonic <tectonic.exe>] [-Template <dir>]
# Run it from independent\. Needs pandoc on the PATH, the RLJ style files (rlj.sty and rlj.bst, kept in
# tools\rlj_template; from https://rlj.org/RLJ_Submission_Template.zip) and, for the PDF, tectonic
# (https://tectonic-typesetting.github.io; tools\bin\tectonic.exe, which git ignores). Without tectonic it stops
# after writing main.tex, which compiles on Overleaf with pdflatex.
param(
    [Parameter(Mandatory = $true)][string]$Paper,
    [string]$Python = "python",
    [string]$Tectonic = "",
    [string]$Template = ""
)
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Tectonic) { $Tectonic = Join-Path $here "bin\tectonic.exe" }
if (-not $Template) { $Template = Join-Path $here "rlj_template" }
$out = Join-Path $Paper "paper\latex"
& $Python (Join-Path $here "md2rlj.py") (Join-Path $Paper "paper\paper_rlc.md") $out --template $Template
if ($LASTEXITCODE -ne 0) { exit 1 }
if (-not (Test-Path $Tectonic)) { "tectonic not found; wrote $out\main.tex only"; exit 0 }
Push-Location $out
& $Tectonic --keep-logs main.tex *> build_output.txt
$code = $LASTEXITCODE
Pop-Location
"tectonic exit code $code"
Select-String -Path (Join-Path $out "build_output.txt") -Pattern "^error|Missing character|Overfull" | Select-Object -First 40 | ForEach-Object { $_.Line }
if ($code -eq 0) { & $Python (Join-Path $here "pdf_pages.py") (Join-Path $out "main.pdf") }
if (Test-Path (Join-Path $out "main.log")) {
    Select-String -Path (Join-Path $out "main.log") -Pattern "^! |Missing character|Output written" | Select-Object -First 20 | ForEach-Object { $_.Line }
}
