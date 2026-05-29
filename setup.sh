#!/bin/bash
# One-time setup — shows progress (not silent). Run: bash setup.sh
set -e

cd "$(dirname "$0")"
echo "=== CMP4501 project setup ==="
echo "Folder: $(pwd)"

if ! command -v python3 &>/dev/null; then
  echo "ERROR: python3 not found. Install Python 3.9+ first."
  exit 1
fi

echo "Python: $(python3 --version)"

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment..."
  python3 -m venv .venv
else
  echo "Using existing .venv"
fi

source .venv/bin/activate
echo "Pip: $(pip --version)"

echo ""
echo "Step 1/2: Installing PyTorch (CPU) — may take 5–15 minutes..."
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu

echo ""
echo "Step 2/2: Installing other packages..."
pip install gymnasium "highway-env>=1.9.1" stable-baselines3 numpy matplotlib \
  tensorboard imageio imageio-ffmpeg shimmy pandas tqdm Pillow

echo ""
python -c "import torch, stable_baselines3, highway_env; print('All imports OK')"
echo ""
echo "=== Setup complete ==="
echo "Next:  source .venv/bin/activate"
echo "       python run_pipeline.py"
