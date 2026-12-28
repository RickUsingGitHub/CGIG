$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$clang = "C:\Program Files\LLVM\bin\clang.exe"
$wasmOpt = "C:\Users\Richa\.gemini\antigravity\scratch\prism-bastion\tools\binaryen\bin\wasm-opt.exe"

$sw = [System.Diagnostics.Stopwatch]::StartNew()
& $clang --target=wasm32 -O3 -flto -nostdlib -fno-builtin -std=c11 `
  -ffp-contract=off -mbulk-memory -msimd128 -mnontrapping-fptoint -msign-ext `
  -Wall -Wextra -Wno-unused-parameter `
  "-Wl,--no-entry" "-Wl,--export-memory" "-Wl,--strip-all" "-Wl,--lto-O3" `
  -o "$here\docs\cgig_raw.wasm" "$here\src\game.c"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$sw.Stop()
$rawBytes = (Get-Item "$here\docs\cgig_raw.wasm").Length

Copy-Item "$here\docs\cgig_raw.wasm" "$here\docs\cgig.wasm" -Force
$optBytes = $rawBytes
if (Test-Path $wasmOpt) {
  & $wasmOpt -O3 --enable-bulk-memory --enable-bulk-memory-opt --enable-mutable-globals `
    --enable-nontrapping-float-to-int --enable-sign-ext --enable-simd `
    "$here\docs\cgig_raw.wasm" -o "$here\docs\cgig_opt.wasm"
  $optBytes = (Get-Item "$here\docs\cgig_opt.wasm").Length
  Remove-Item "$here\docs\cgig_opt.wasm" -Force
}
Remove-Item "$here\docs\cgig_raw.wasm" -Force
Write-Output ("CGIG built in {0:N2}s | clang-O3={1} B (shipped) | wasm-opt-O3={2} B" -f $sw.Elapsed.TotalSeconds, $rawBytes, $optBytes)
