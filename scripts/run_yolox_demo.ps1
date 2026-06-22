param(
    [int]$Epochs = 20,
    [int]$Batch = 8,
    [int]$Devices = 1,
    [switch]$PrepareOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RepoRoot

uv run python scripts/generate_stamp_dataset.py --clean
uv run python scripts/prepare_yolox_coco.py --copy-images

if ($PrepareOnly) {
    Write-Host "Prepared dataset/stamp_detection_yolox and scripts/yolox_stamp_exp.py"
    exit 0
}

$YoloxTrain = Join-Path $RepoRoot "external/YOLOX/tools/train.py"
if (-not (Test-Path $YoloxTrain)) {
    Write-Host "YOLOX is not installed in external/YOLOX."
    Write-Host "Install it with:"
    Write-Host "  git clone https://github.com/Megvii-BaseDetection/YOLOX external/YOLOX"
    Write-Host "  pip install -v -e external/YOLOX"
    exit 1
}

uv run python $YoloxTrain `
    -f scripts/yolox_stamp_exp.py `
    -d $Devices `
    -b $Batch `
    --fp16 `
    -o `
    "max_epoch=$Epochs"
