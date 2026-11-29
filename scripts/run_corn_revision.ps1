# Corn-only revision: re-runs the whole study on Zea mays images only, in the order the thesis
# describes, and commits the results. Run from anywhere; it works in the repo it lives in.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_corn_revision.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_corn_revision.ps1 -NoPush   # commit only
#
# Resumable: every training run whose three models already finished is skipped, CV skips finished
# folds, and finished evaluation stages are skipped, so after a crash or sleep just run it again.
# Keep the laptop plugged in. Total time on an RTX 4070 Laptop GPU: roughly 4-6 hours (VGG16 is
# most of it).
#
# Steps (decision rules are fixed in the code before any result is seen):
#   1. Module 1: corn-only manifest, image cache, split lock (gate G6 checks every result against it)
#   2. LR sweep: config A at 1e-3, 1e-4, 1e-5, 1e-6 -> select_lr.py picks the rate (validation only)
#   3. Ablation: A (seeds 42, 43), B (42), C (42, 43) -> compare_ablation.py picks the config
#   4. Final models: winner's seed-42 checkpoint; extra seeds 43 and 44 for stability
#   5. Holdout test (once) + GPU latency (+ re-measure if unstable, scenario S16) + FLOPs/CPU latency
#   6. 5-fold cross-validation with the chosen recipe
#   7. Aggregate -> Module 3 statistics -> error analysis (incl. Grad-CAM) -> thesis tables
#   8. git add -f the results, commit, push

param(
    [switch]$NoPush,
    [int]$LatencyIdleMinutes = 10
)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo
$Py = Join-Path $Repo "venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { throw "No venv at $Py. Create it first (README: Venv / Install)." }
$Models = @("mobilenetv2", "resnet18", "vgg16")
$Reports = "outputs\reports\corn"
New-Item -ItemType Directory -Force -Path $Reports | Out-Null
Start-Transcript -Path (Join-Path $Reports "pipeline_log.txt") -Append | Out-Null

function Log($msg) { Write-Host "`n[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] === $msg ===" -ForegroundColor Cyan }

# Plain $args (no param block), so "-m" and "--tag" pass straight through to Python. Piping stdout
# through Out-Host puts it in the transcript log; PYTHONUNBUFFERED keeps it live on screen.
$env:PYTHONUNBUFFERED = "1"
function Py {
    & $Py @args | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Command failed (exit $LASTEXITCODE): python $($args -join ' ')" }
}

function PyOut($code) {
    $out = & $Py -c $code
    if ($LASTEXITCODE -ne 0) { throw "Python snippet failed: $code" }
    return ($out | Select-Object -Last 1).Trim()
}

function TrainingDone($tag) {
    foreach ($m in $Models) {
        if (-not (Test-Path "outputs\runs\$tag\train\${m}_history.json")) { return $false }
        if (-not (Test-Path "saved_models\$tag\${m}_best.pth")) { return $false }
    }
    return $true
}

function Train($config, $lr, $seed, $tag) {
    if (TrainingDone $tag) { Write-Host "skip $tag (already trained)"; return }
    Log "Train $tag (config $config, lr $lr, seed $seed)"
    Py -m src.module2_training.train_all --config $config --lr $lr --seed $seed --tag $tag
}

function StageDone($tag, $stage) {
    foreach ($m in $Models) { if (-not (Test-Path "outputs\runs\$tag\$stage\$m.json")) { return $false } }
    return $true
}

# Refuse to start with uncommitted changes to tracked code: every result records the commit it ran on.
$dirty = git status --porcelain --untracked-files=no -- src scripts
if ($dirty) { throw "Uncommitted changes in src/ or scripts/. Commit or stash them first:`n$dirty" }
$battery = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue
if ($battery -and $battery.BatteryStatus -eq 1) {
    Write-Warning "The laptop is on battery. Plug it in: a multi-hour GPU run will drain it and may throttle."
}
& $Py -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('GPU:', torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw "PyTorch cannot see the GPU (README: Verify the PyTorch install)." }

# ---------------------------------------------------------------------------------------------
Log "1. Module 1: corn-only manifest, cache, split lock"
Py -m src.module1_preprocessing.build_manifest
# Every run records whether the working tree was clean; commit the rebuilt manifest first if it changed.
if (git status --porcelain -- datasets/manifest.csv) {
    git add -f datasets/manifest.csv
    git commit -m "data: corn-only manifest rebuilt from datasets/corn"
}
Py -m src.module1_preprocessing.build_cache
Py -m src.module1_preprocessing.preprocessing --lock-split
Py -m src.module1_preprocessing.preprocessing

# ---------------------------------------------------------------------------------------------
Log "2. Learning-rate sweep (config A, validation loss only)"
foreach ($lr in @("0.001", "0.0001", "0.00001", "0.000001")) { Train "A" $lr 42 "corn-lr-$lr" }
Py -m src.module2_training.select_lr
$LR = PyOut "import json; print(repr(json.load(open(r'$Reports\lr_sweep\decision.json'))['learning_rate']))"
Write-Host "Chosen learning rate: $LR"

# ---------------------------------------------------------------------------------------------
Log "3. Ablation (A, B, C at lr $LR; validation loss only)"
Train "A" $LR 42 "corn-abl-A-s42"
Train "A" $LR 43 "corn-abl-A-s43"
Train "B" $LR 42 "corn-abl-B-s42"
Train "C" $LR 42 "corn-abl-C-s42"
Train "C" $LR 43 "corn-abl-C-s43"
Py -m src.module2_training.compare_ablation --prefix corn-abl- --out-dir "$Reports\ablation"
$second = PyOut "import json; print(json.load(open(r'$Reports\ablation\decision.json'))['recommend_second_seed_for'] or '')"
if ($second) {
    Train $second $LR 43 "corn-abl-$second-s43"
    Py -m src.module2_training.compare_ablation --prefix corn-abl- --out-dir "$Reports\ablation"
}
$W = PyOut "import json; print(json.load(open(r'$Reports\ablation\decision.json'))['winner'])"
Write-Host "Chosen configuration: $W"

# ---------------------------------------------------------------------------------------------
Log "4-5. Holdout test (seed 42) and GPU latency"
$Ckpt = "corn-abl-$W-s42"
if (-not (StageDone "corn-final" "holdout")) { Py -m src.module2_training.evaluate --tag corn-final --checkpoint-tag $Ckpt --holdout }
if (-not (StageDone "corn-final" "latency")) { Py -m src.module2_training.evaluate --tag corn-final --checkpoint-tag $Ckpt --latency }
$stable = PyOut "import json; print(all(json.load(open(rf'outputs\runs\corn-final\latency\{m}.json'))['passes_agree'] for m in ('mobilenetv2','resnet18','vgg16')))"
$RepeatTags = @()
if ($stable -ne "True") {
    Log "GPU latency unstable between passes (scenario S16): 3 re-measurements after $LatencyIdleMinutes-minute idles"
    foreach ($r in 1..3) {
        $t = "corn-final-lat-r$r"
        if (-not (StageDone $t "latency")) {
            Start-Sleep -Seconds (60 * $LatencyIdleMinutes)
            Py -m src.module2_training.evaluate --tag $t --checkpoint-tag $Ckpt --latency
        }
        $RepeatTags += $t
    }
}
if (-not (StageDone "corn-final" "cpu_profile")) { Py -m src.module2_training.evaluate --tag corn-final --checkpoint-tag $Ckpt --cpu-profile }

Log "4. Extra seeds 43 and 44 (stability), each evaluated once on the holdout test set"
$SeedTags = @()
foreach ($s in 43, 44) {
    $ck = "corn-abl-$W-s$s"
    if (-not (TrainingDone $ck)) { $ck = "corn-final-train-s$s"; Train $W $LR $s $ck }
    $t = "corn-final-s$s"
    if (-not (StageDone $t "holdout")) { Py -m src.module2_training.evaluate --tag $t --checkpoint-tag $ck --holdout }
    $SeedTags += $t
}

# ---------------------------------------------------------------------------------------------
Log "6. 5-fold cross-validation (config $W, lr $LR)"
Py -m src.module2_training.evaluate --tag corn-final --config $W --lr $LR --cv

# ---------------------------------------------------------------------------------------------
Log "7. Aggregate, Module 3 statistics, error analysis, thesis tables"
$agg = @("-m", "src.module2_training.evaluate", "--tag", "corn-final", "--config", $W, "--lr", $LR, "--aggregate",
         "--seed-tags", ($SeedTags -join ","))
if ($RepeatTags.Count -gt 0) { $agg += @("--latency-repeat-tags", ($RepeatTags -join ",")) }
Py @agg
Py -m src.module3_statistics.run_all --tag corn-final
Py -m src.module3_statistics.error_analysis --tag corn-final --seed-tags ($SeedTags -join ",") --checkpoint-tag $Ckpt --model-checks
Py -m src.module3_statistics.thesis_tables --tag corn-final
Py -m src.module3_statistics.plot_profile --tag corn-final

# Chapter IV.C figures and the appendix console output. A failed check is reported but does not stop
# the commit: the results above are already complete, and the transcript shows which check failed.
Log "7b. Chapter IV.C walkthrough (figures and console screenshots)"
& $Py -m src.walkthrough.trace_pipeline | Out-Host
if ($LASTEXITCODE -ne 0) { Write-Warning "Walkthrough: at least one [CHECK FAIL]; see outputs\walkthrough\console_walkthrough.txt" }

# ---------------------------------------------------------------------------------------------
Log "8. Commit the results"
git add -f datasets/manifest.csv $Reports
foreach ($d in Get-ChildItem -Directory outputs\runs -Filter "corn-*") { git add -f $d.FullName }
if (Test-Path outputs\walkthrough) { git add -f outputs\walkthrough }
git commit -m "exp(corn): corn-only re-run -- LR sweep, ablation (config $W, lr $LR), final benchmark, statistics, error analysis"
if (-not $NoPush) { git push -u origin HEAD }

Log "Done. Thesis numbers: outputs\runs\corn-final\thesis_tables.md | error analysis: outputs\runs\corn-final\error_analysis\error_analysis.md"
Stop-Transcript | Out-Null
