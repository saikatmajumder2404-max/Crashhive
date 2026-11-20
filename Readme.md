# CrashHive Backend - Modular Architecture

A modular, driver-function-based backend for car damage detection using Qwen3-VL, YOLO, and SAM.
# Architechture
crashhive_backend/
├── api/
│   └── main.py                 # FastAPI entrypoint
├── config/
│   └── settings.py             # Pydantic settings
├── core/
│   └── context.py              # PipelineContext (state carrier)
├── drivers/                    # Orchestrators that chain the pipeline
│   ├── pipeline_driver.py      # Master driver
│   ├── model_driver.py         # Model loading driver
│   ├── detection_driver.py     # YOLO + SAM driver
│   ├── localization_driver.py  # VLM part-finding driver
│   ├── probing_driver.py       # VLM crop-probing driver
│   └── verdict_driver.py       # Quorum logic driver
├── services/                   # Business logic & model wrappers
│   ├── vlm_service.py          # Qwen3-VL wrappers
│   ├── damage_service.py       # YOLO + SAM wrappers
│   └── verdict_service.py      # Quorum math
└── utils/                      # Pure functions, no state
    ├── vision_utils.py         # IoU, specular masks, resizing
    └── file_utils.py           # Image loading
## Installation
```bash
conda activate crashhive
bash install.sh
```

## Usage
### Run as API Server
```bash
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### API Endpoints
- **Health check**:
```bash
curl http://localhost:8000/health
```

- **Trigger analysis**:
```bash
curl -X POST "http://localhost:8000/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "base_dir": "/home/subhadip/Crashhive/Damage_truck/",
    "vehicle": "truck",
    "max_images": 1,
    "output_dir": "outputs_api"
  }'
```

- **Get results**:
```bash
curl "http://localhost:8000/verdicts?output_dir=outputs_api"
```

### Run Pipeline Directly (CLI / Script)
```python
import asyncio
from config.settings import Settings
from core.context import PipelineContext
from drivers.pipeline_driver import run_inference_pipeline
from utils.file_utils import load_images_from_dir

settings = Settings(
    base_dir="/home/subhadip/Crashhive/Damage_truck/",
    vehicle="truck",
    max_images=1
)

images, files = load_images_from_dir(settings.base_dir, settings.max_images)

ctx = PipelineContext(
    settings=settings,
    image_paths=[],
    images=images,
    files=files
)

ctx = asyncio.run(run_inference_pipeline(ctx))
```