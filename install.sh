#!/bin/bash
set -e

echo "Installing CrashHive API dependencies (CPU-optimized, no TensorFlow)..."
pip install --no-cache-dir -r requirements.txt

echo "Verifying core imports..."
python -c "
import numpy, torch, transformers, ultralytics, cv2
import fastapi, uvicorn, pydantic_settings, httpx
print(f'numpy:        {numpy.__version__}')
print(f'torch:        {torch.__version__}')
print(f'transformers: {transformers.__version__}')
print(f'ultralytics:  {ultralytics.__version__}')
print(f'cv2:          {cv2.__version__}')
print(f'fastapi:      {fastapi.__version__}')
print('All imports successful!')
"
