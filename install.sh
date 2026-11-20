#!/bin/bash
set -e  # Stop on first error

echo " Activating crashhive1 conda env..."
#conda init bash
#conda activate crashhive1

echo " STEP 1: Pin NumPy to 1.x FIRST (critical! TF 2.x crashes on NumPy 2.x)"
pip install "numpy==1.26.4"

echo " STEP 2: Install PyTorch CPU-only wheels (no CUDA, no GPU drama)"
pip install torch==2.5.1+cpu torchvision==0.20.1+cpu torchaudio==2.5.1+cpu \
    --extra-index-url https://download.pytorch.org/whl/cpu

echo " STEP 3: Install Transformers + HF ecosystem (transformers>=4.57.0 for Qwen3-VL)"
pip install "transformers>=4.57.0" \
            bitsandbytes==0.45.0 \
            accelerate==1.3.0 \
            "safetensors>=0.4.5" \
            "huggingface_hub>=0.36.0"

echo "  STEP 4: Vision models (YOLO + SAM + OpenCV + Pillow)"
pip install ultralytics==8.3.52 \
            opencv-python==4.10.0.84 \
            "pillow>=10.4.0"

echo " STEP 5: TensorFlow LAST (after numpy is pinned)"
pip install tensorflow==2.15.0

echo " STEP 6: Scientific / utility libs"
pip install scipy==1.13.1 \
            "pyyaml>=6.0" \
            "tqdm>=4.66.0" \
            "requests>=2.31.0" \
            "filelock>=3.13.0" \
            "packaging>=24.0" \
            sympy==1.13.1 \
            networkx==3.4.2 \
            jinja2==3.1.6 \
            fsspec==2024.12.0 \
            "typing-extensions>=4.12.2"

echo " STEP 7: Backend API dependencies for our modular architecture"
pip install fastapi==0.115.0 \
            "uvicorn[standard]==0.32.0" \
            pydantic-settings==2.6.0 \
            python-multipart==0.0.12

echo ""
echo "DONE! Verifying install..."
python -c "
import numpy, torch, transformers, tensorflow, ultralytics, cv2
import fastapi, uvicorn, pydantic_settings
print(f'numpy:        {numpy.__version__}')
print(f'torch:        {torch.__version__}')
print(f'transformers: {transformers.__version__}')
print(f'tensorflow:   {tensorflow.__version__}')
print(f'ultralytics:  {ultralytics.__version__}')
print(f'cv2:          {cv2.__version__}')
print(f'fastapi:      {fastapi.__version__}')
print('All imports successful!')
"