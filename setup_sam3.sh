#!/usr/bin/env bash
# SAM3 setup script — uses the project Python venv at .venv/
# Usage: bash setup_sam3.sh

set -e
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$REPO_DIR/.venv"
PYTHON="$VENV/bin/python"
PIP="$VENV/bin/pip"

echo "=== Using venv: $VENV ==="

echo "=== Step 1: Install SAM3 + deps ==="
$PIP install -e "$REPO_DIR[notebooks]" --no-deps
$PIP install timm ftfy regex iopath typing_extensions "huggingface_hub>=0.20" \
    "opencv-python==4.10.0.84" matplotlib einops scikit-image scikit-learn decord \
    pillow "numpy<2,>=1.26" pycocotools psutil

echo "=== Step 2: Verify torch + CUDA ==="
$PYTHON -c "
import torch
print(f'  torch     : {torch.__version__}')
print(f'  CUDA avail: {torch.cuda.is_available()}')
print(f'  CUDA ver  : {torch.version.cuda}')
print(f'  GPU       : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"none\"}')"

echo ""
echo "=== Step 3: HuggingFace login (required for model checkpoint) ==="
echo "  1. Visit https://huggingface.co/facebook/sam3 and accept Meta's license"
echo "  2. Get your token from https://huggingface.co/settings/tokens"
echo "  3. Run: $VENV/bin/huggingface-cli login"
echo ""
echo "=== Setup complete. Run the demo with: ==="
echo "   $PYTHON $REPO_DIR/webcam_demo.py"
