param(
    [string]$Python = "python",
    [ValidateSet("runtime", "seeds", "sensitivity", "all")]
    [string]$Mode = "runtime",
    [switch]$AllowLowMemoryGpu,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$NerfDir = Join-Path $ProjectRoot "nerf-ours"
$BaseDir = Join-Path $ProjectRoot "paper_materials\mandatory_experiments\logs_4090_halfres"
$StdoutDir = Join-Path $ProjectRoot "paper_materials\mandatory_experiments\stdout_halfres"
New-Item -ItemType Directory -Force -Path $BaseDir, $StdoutDir | Out-Null

function Get-GpuMemoryMiB {
    try {
        $line = (& nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
        if ($line) { return [int]($line.Trim()) }
    } catch {}
    return 0
}

$gpuMem = Get-GpuMemoryMiB
if ($gpuMem -lt 16000 -and -not $AllowLowMemoryGpu) {
    Write-Host "Detected GPU memory: $gpuMem MiB"
    Write-Host "This experiment queue is intended for the RTX 4090 / 24 GB environment used by the manuscript."
    Write-Host "Rerun with -AllowLowMemoryGpu only for smoke tests; do not mix low-memory GPU runtimes into the paper."
    exit 2
}

function New-JobSpec {
    param(
        [string]$Stage,
        [string]$Scene,
        [string]$ExpName,
        [string[]]$Args
    )
    [PSCustomObject]@{
        Stage = $Stage
        Scene = $Scene
        ExpName = $ExpName
        Args = $Args
    }
}

$commonLego = @(
    "--config", "configs/lego.txt",
    "--datadir", "data/nerf_datasets/nerf_synthetic/lego",
    "--basedir", $BaseDir,
    "--no_reload",
    "--profile_runtime",
    "--half_res",
    "--N_rand", "4096",
    "--N_samples", "64",
    "--N_importance", "128",
    "--seed", "0"
)

$runtimeJobs = @(
    New-JobSpec "runtime" "Lego" "tvc_runtime_lego_progressive_e18_seed0" @(
        "--expname", "tvc_runtime_lego_progressive_e18_seed0",
        "--n_epoch", "18",
        "--init_level", "2",
        "--subdivide_every", "3",
        "--subdivide_thres", "0.001",
        "--randSamp_perc", "1.0"
    ),
    New-JobSpec "runtime" "Lego" "tvc_runtime_lego_static_d7_prune001_e18_seed0" @(
        "--expname", "tvc_runtime_lego_static_d7_prune001_e18_seed0",
        "--n_epoch", "18",
        "--init_level", "7",
        "--subdivide_every", "999",
        "--prune_after_epoch", "3",
        "--prune_loss_thres", "0.001",
        "--coarse_ray_ratio", "0.20",
        "--coarse_min_rays", "10",
        "--randSamp_perc", "1.0"
    ),
    New-JobSpec "runtime" "Lego" "tvc_runtime_lego_splitonly_meanstd_e18_seed0" @(
        "--expname", "tvc_runtime_lego_splitonly_meanstd_e18_seed0",
        "--n_epoch", "18",
        "--init_level", "7",
        "--subdivide_every", "999",
        "--prune_after_epoch", "3",
        "--prune_loss_thres", "0.001",
        "--coarse_ray_ratio", "0.20",
        "--coarse_min_rays", "10",
        "--dynamic_tree_update",
        "--dynamic_update_after_epoch", "4",
        "--dynamic_update_every", "1",
        "--dynamic_merge_loss_thres", "0.005",
        "--dynamic_split_only",
        "--dynamic_split_loss_thres", "0.001",
        "--dynamic_split_metric", "mean_std",
        "--dynamic_split_std_weight", "1.0",
        "--dynamic_split_max_depth", "1",
        "--randSamp_perc", "1.0"
    )
)

$seedJobs = @()
foreach ($seed in @(0, 1, 2)) {
    $seedCommon = $commonLego.Clone()
    $seedIndex = [array]::IndexOf($seedCommon, "--seed")
    if ($seedIndex -lt 0) { throw "Internal script error: --seed not found in common arguments." }
    $seedCommon[$seedIndex + 1] = "$seed"
    $seedJobs += New-JobSpec "seeds" "Lego" "tvc_seed${seed}_lego_progressive_e4" @(
        "--expname", "tvc_seed${seed}_lego_progressive_e4",
        "--n_epoch", "4",
        "--init_level", "5",
        "--subdivide_every", "999",
        "--randSamp_perc", "1.0"
    )
    $seedJobs[-1] | Add-Member -NotePropertyName CommonArgs -NotePropertyValue $seedCommon -Force
    $seedJobs += New-JobSpec "seeds" "Lego" "tvc_seed${seed}_lego_soft_t010_r020_e4" @(
        "--expname", "tvc_seed${seed}_lego_soft_t010_r020_e4",
        "--n_epoch", "4",
        "--init_level", "5",
        "--subdivide_every", "999",
        "--prune_after_epoch", "1",
        "--prune_loss_thres", "0.010",
        "--coarse_ray_ratio", "0.20",
        "--coarse_min_rays", "10",
        "--randSamp_perc", "1.0"
    )
    $seedJobs[-1] | Add-Member -NotePropertyName CommonArgs -NotePropertyValue $seedCommon -Force
}

$sensitivityJobs = @(
    New-JobSpec "sensitivity" "Lego" "tvc_sens_lego_soft_t015_r020_e4" @(
        "--expname", "tvc_sens_lego_soft_t015_r020_e4",
        "--n_epoch", "4",
        "--init_level", "5",
        "--subdivide_every", "999",
        "--prune_after_epoch", "1",
        "--prune_loss_thres", "0.015",
        "--coarse_ray_ratio", "0.20",
        "--coarse_min_rays", "10",
        "--randSamp_perc", "1.0"
    ),
    New-JobSpec "sensitivity" "Lego" "tvc_sens_lego_soft_t010_r010_e4" @(
        "--expname", "tvc_sens_lego_soft_t010_r010_e4",
        "--n_epoch", "4",
        "--init_level", "5",
        "--subdivide_every", "999",
        "--prune_after_epoch", "1",
        "--prune_loss_thres", "0.010",
        "--coarse_ray_ratio", "0.10",
        "--coarse_min_rays", "10",
        "--randSamp_perc", "1.0"
    ),
    New-JobSpec "sensitivity" "Lego" "tvc_sens_lego_soft_t010_r040_e4" @(
        "--expname", "tvc_sens_lego_soft_t010_r040_e4",
        "--n_epoch", "4",
        "--init_level", "5",
        "--subdivide_every", "999",
        "--prune_after_epoch", "1",
        "--prune_loss_thres", "0.010",
        "--coarse_ray_ratio", "0.40",
        "--coarse_min_rays", "10",
        "--randSamp_perc", "1.0"
    )
)

foreach ($job in ($runtimeJobs + $sensitivityJobs)) {
    $job | Add-Member -NotePropertyName CommonArgs -NotePropertyValue $commonLego -Force
}

$jobs = @()
if ($Mode -eq "runtime" -or $Mode -eq "all") { $jobs += $runtimeJobs }
if ($Mode -eq "seeds" -or $Mode -eq "all") { $jobs += $seedJobs }
if ($Mode -eq "sensitivity" -or $Mode -eq "all") { $jobs += $sensitivityJobs }

Push-Location $NerfDir
try {
    foreach ($job in $jobs) {
        $done = Join-Path $BaseDir ($job.ExpName + ".done")
        if ((Test-Path $done) -and -not $Force) {
            Write-Host "Skipping completed job: $($job.ExpName)"
            continue
        }

        $trainOut = Join-Path $StdoutDir ($job.ExpName + "_train.txt")
        $renderOut = Join-Path $StdoutDir ($job.ExpName + "_render.txt")
        $args = @($job.CommonArgs + $job.Args)

        Write-Host "Running train: $($job.ExpName)"
        $oldPyUnbuffered = $env:PYTHONUNBUFFERED
        $env:PYTHONUNBUFFERED = "1"
        try {
            & $Python run_nerf.py @args *> $trainOut
            if ($LASTEXITCODE -ne 0) { throw "Training failed for $($job.ExpName). See $trainOut" }
        } finally {
            $env:PYTHONUNBUFFERED = $oldPyUnbuffered
        }

        Write-Host "Rendering test set: $($job.ExpName)"
        $renderArgs = @(
            "--config", "configs/lego.txt",
            "--datadir", "data/nerf_datasets/nerf_synthetic/lego",
            "--basedir", $BaseDir,
            "--expname", $job.ExpName,
            "--half_res",
            "--render_only",
            "--render_test"
        )
        & $Python run_nerf.py @renderArgs *> $renderOut
        if ($LASTEXITCODE -ne 0) { throw "Render failed for $($job.ExpName). See $renderOut" }

        Set-Content -LiteralPath $done -Value "$(Get-Date -Format s)`t$($job.Stage)`t$($job.Scene)`t$($job.ExpName)"
    }
} finally {
    Pop-Location
}

Write-Host "Experiment queue finished. Logs: $BaseDir"
