#!/bin/bash
# New - 2026-11-15: runs inside the container; the venv reuses the image's CUDA torch
set -euo pipefail
ENV="$1"
CODE="$2"
VGGT="git+https://github.com/facebookresearch/vggt@a288dd0f14786c93483e45524328726ab7b1b4ce"
if [ -x "$ENV/bin/python" ]; then
  echo "environment exists at $ENV; delete it to rebuild"
else
  python -m venv --system-site-packages "$ENV"
fi
"$ENV/bin/python" -m pip install -q -r "$CODE/tools/vision/requirements.txt"
"$ENV/bin/python" -m pip install -q --no-deps "$VGGT"
"$ENV/bin/python" -c "import torch, open3d, cv2, sklearn, vggt; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())"
