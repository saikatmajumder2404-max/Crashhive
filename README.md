# CrashHive Backend API

Modular FastAPI service for vehicle damage detection combining **YOLO** segmentation, **SAM** mask refinement, and **Qwen3-VL** part localization + crop probing with cross-view quorum verdicts.

---

## Project Structure

```text
Crashhive/
├── application.py                  # FastAPI entrypoint (`application`, `app` alias, `lifespan`)
├── API/
│   ├── __init__.py
│   ├── analyzeController.py        # POST /analyze, POST /analyze/upload
│   ├── jobController.py            # GET /jobs/{job_id}
│   ├── healthController.py         # GET /health
│   ├── verdictController.py        # GET /verdicts
│   └── schemas.py                  # InferenceRequest, InferenceResponse
├── Helper/
│   ├── __init__.py
│   ├── modelModule/modelHelper.py
│   ├── detectionModule/
│   │   ├── detectionHelper.py
│   │   └── yoloSamHelper.py
│   ├── localizationModule/localizationHelper.py
│   ├── probingModule/
│   │   ├── probingHelper.py
│   │   └── glareHelper.py
│   ├── verdictModule/verdictHelper.py
│   └── pipelineModule/
│       ├── pipelineContext.py
│       └── pipelineHelper.py
├── Utils/
│   ├── __init__.py
│   ├── fileUtils.py
│   ├── visionUtils.py
│   └── jobStore.py
├── Config/
│   ├── __init__.py
│   └── settings.py
├── tests/
│   ├── test_api.py
│   └── test_components.py
├── outputs/                        # Local verdicts output directory
├── requirements.txt
├── Dockerfile
├── Procfile
└── README.md
```

---

## Quick Start

### Uvicorn (local development)

```bash
pip install -r requirements.txt
uvicorn application:application --host 0.0.0.0 --port 8000
```

### Gunicorn (`Procfile` / AWS Elastic Beanstalk)

```bash
gunicorn -k uvicorn.workers.UvicornWorker -w 1 -b 0.0.0.0:8000 application:application
```

### Docker

```bash
docker build -t crashhive-api .
docker run -p 8000:8000 crashhive-api
```

### Tests

```bash
PRELOAD_MODELS=false python -m unittest discover -s tests -v
```

---

## Environment Variables

`Config/settings.py` reads uppercase/lowercase environment variables and `.env` via Pydantic `BaseSettings`.

| Name | Default | Purpose |
| :--- | :--- | :--- |
| `PRELOAD_MODELS` | `true` | Preload Qwen3-VL, YOLO, and SAM during FastAPI `lifespan` startup (`false` loads lazily on first request). |
| `MODEL_ID` | `Qwen/Qwen3-VL-2B-Instruct` | Hugging Face VLM model identifier. |
| `DTYPE` | `bfloat16` | Model precision (`bfloat16` or `float32`). |
| `BASE_DIR` | `""` | Default server-side image folder for `Settings`. |
| `OUTPUT_DIR` | `outputs` | Directory where `verdicts.json` is written and read. |
| `VEHICLE` | `truck` | Default vehicle profile (`truck`, `sedan`, `hatchback`). |
| `CPU_THREADS` | `os.cpu_count() or 4` | PyTorch CPU thread count (`torch.set_num_threads`). |
| `PORT` | `8000` | HTTP listen port used when launching `python application.py`. |
| `CUDA_VISIBLE_DEVICES` | `""` | Defaults to `""` in `application.py` (`setdefault`), forcing CPU-only execution unless set in the host environment. |
| `HF_HOME` | `~/.cache/huggingface` | Root cache directory for Hugging Face downloads (override to mount persistent/shared storage). |
| `HF_HUB_CACHE` | `$HF_HOME/hub` | Hub cache location for `Qwen/Qwen3-VL-2B-Instruct`, `facebook/sam-vit-base`, and `mitbersh/car-damage-segmentation`. |
| `YOLO_CONFIG_DIR` | `~/.config/Ultralytics` | Ultralytics configuration/cache directory. |

---

## Deployment Notes

- **Single worker:** `Procfile` runs Gunicorn with `-w 1` (`1` worker process) because each worker loads its own copies of Qwen3-VL, YOLO, and SAM into memory and `_JOBS` is process-local.
- **Model loading:** With `PRELOAD_MODELS=true`, models load during startup (`lifespan`) before serving traffic; with `PRELOAD_MODELS=false`, models load lazily on the first inference request and `GET /health` immediately returns `200` (`models_loaded: false`).
- **In-memory job store:** `_JOBS` in `Utils/jobStore.py` stores job status and results in process memory; jobs are lost on restart and are not shared across multiple instances.
- **Local disk outputs:** `verdicts.json` is written under `OUTPUT_DIR` (`outputs/` by default) on local instance disk; `Helper/pipelineModule/pipelineHelper.py` creates the directory automatically if missing.

---

## Execution Workflow

```mermaid
flowchart TD
    A["Client Request: POST /analyze/upload or POST /analyze"] --> B["Validate vehicle & decode images"]
    B --> C{"sync=true?"}
    C -- No --> D["Register job in _JOBS (queued) & schedule BackgroundTasks"]
    C -- Yes --> E["Run inline in worker thread via asyncio.to_thread"]
    D --> E
    E --> F["_ensure_models_loaded(): thread-safe load of Qwen3-VL, YOLO, SAM"]
    F --> G["Per-Image Loop in run_inference_pipeline"]
    G --> G1["1. run_detection_driver: YOLO detect + SAM refine"]
    G1 --> G2["2. run_localization_driver: Qwen3-VL part boxes"]
    G2 --> G3["3. run_probing_driver: VLM crop probe + glare suppression + YOLO fusion"]
    G3 --> H["run_verdict_driver: compute_quorum_verdicts across all views"]
    H --> I["Update _JOBS (completed) & optionally save verdicts.json"]
```

### Stage-by-Stage Pipeline Flow

1. **Startup / Model Preload (`application.lifespan` -> `modelHelper._ensure_models_loaded`)**: When `PRELOAD_MODELS=true`, FastAPI loads Qwen3-VL, YOLO, and SAM once into `_GLOBAL_MODELS` under `_MODEL_LOCK`.
2. **Request Ingestion (`analyzeController.analyze_upload` / `analyze_fleet`)**: Validates `vehicle` against `Settings.parts_by_vehicle`, loads and caps images to `1024x1024` RGB (`Utils/fileUtils.py`), and assigns a `job_id`.
3. **Worker Offload (`pipelineHelper._run_pipeline_job` -> `_run_pipeline_sync`)**: Offloads CPU-heavy inference to a worker thread via `asyncio.to_thread` so `GET /health` and `GET /jobs/{job_id}` stay responsive.
4. **Detection & Refinement (`detectionHelper.run_detection_driver`)**: Runs YOLO (`yoloSamHelper.yolo_damage`), refines masks with SAM (`yoloSamHelper.get_sam_masks`), and keeps YOLO masks when SAM fails or inflates >4x.
5. **Part Localization (`localizationHelper.run_localization_driver`)**: Prompts Qwen3-VL (`localizationHelper.localize_parts`) for normalized `0-1000` part bounding boxes, pads/scales to pixel coordinates, and deduplicates (`IoU > 0.5`).
6. **Crop Probing & Fusion (`probingHelper.run_probing_driver`)**: Classifies each part crop (`probingHelper.probe_crop`), re-probes glare-suppressed crops (`visionUtils.suppress_specular`) on reflective parts/highlights, and fuses VLM probabilities with YOLO/SAM overlap (`yoloSamHelper.support`).
7. **Quorum Verdict (`verdictHelper.run_verdict_driver`)**: Aggregates best record per view per part (`verdictHelper.compute_quorum_verdicts`) into `DAMAGED`, `NEEDS REVIEW`, or `no damage flagged`.

---

## API Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns `{"status": "healthy", "version": "2.0.0", "models_loaded": bool}` (no auth, no model load). |
| `POST` | `/analyze/upload` | Multipart upload (`files`, `vehicle`, optional `sync`, `output_dir`). |
| `POST` | `/analyze` | Batch analysis from server directory (`base_dir`, `vehicle`, `max_images`, `output_dir`). |
| `GET` | `/jobs/{job_id}` | Returns job state (`queued`, `running`, `completed`, `failed`), `verdicts`, and `error`. |
| `GET` | `/verdicts` | Reads persisted `<output_dir>/verdicts.json` (defaults to `outputs`). |

---

## Function-by-Function Reference

### `application.py` & `API/` — Entrypoint, Schemas & Controllers

- **`lifespan(_app: FastAPI)`** (`application.py`, `async` context manager) — Preloads `_GLOBAL_MODELS` in a background thread at startup when `Settings().preload_models` is `True`.
- **`InferenceRequest`** (`API/schemas.py`, `BaseModel`) — JSON body schema for `POST /analyze` (`base_dir: str`, `vehicle: str = "truck"`, `max_images: int = 0`, `output_dir: str = "outputs"`).
- **`InferenceResponse`** (`API/schemas.py`, `BaseModel`) — JSON response schema for `POST /analyze` (`status`, `message`, `output_dir`, `job_id`).
- **`analyze_fleet(req: InferenceRequest, bg: BackgroundTasks) -> InferenceResponse`** (`API/analyzeController.py`, `async`, `POST /analyze`) — Validates `vehicle` and `base_dir`, loads images via `load_images_from_dir`, registers a `queued` job in `_JOBS`, schedules `_run_pipeline_job`, and returns `InferenceResponse`.
- **`analyze_upload(bg: BackgroundTasks, files: List[UploadFile], vehicle: str = "truck", sync: bool = False, output_dir: Optional[str] = None)`** (`API/analyzeController.py`, `async`, `POST /analyze/upload`) — Validates `vehicle`, decodes uploaded bytes via `load_images_from_bytes`, and either executes inline (`sync=True`) via `asyncio.to_thread` or queues a background job (`sync=False`).
- **`get_job(job_id: str)`** (`API/jobController.py`, `async`, `GET /jobs/{job_id}`) — Looks up `job_id` in `_JOBS` under `_JOBS_LOCK` or raises `HTTPException(404)`.
- **`health_check()`** (`API/healthController.py`, `async`, `GET /health`) — Reports service status, API version `"2.0.0"`, and whether `{"vlm", "yolo", "sam"}` are present in `_GLOBAL_MODELS`.
- **`get_verdicts(output_dir: str = "outputs")`** (`API/verdictController.py`, `async`, `GET /verdicts`) — Loads and returns JSON from `<output_dir>/verdicts.json` or raises `HTTPException(404)`.

---

### `Config/settings.py` — Runtime & Model Configuration

- **`Settings`** (`class`, `BaseSettings`) — Pydantic v2 settings loaded from environment variables / `.env` (`case_sensitive=False`):
  - **Runtime & Paths:** `base_dir` (`""`), `output_dir` (`"outputs"`), `preload_models` (`True`), `cpu_threads` (`os.cpu_count() or 4`).
  - **Models & Sizing:** `model_id` (`"Qwen/Qwen3-VL-2B-Instruct"`), `dtype` (`"bfloat16"`), `max_images` (`0`), `vlm_side` (`512`), `crop_side` (`256`), `perms` (`1`), `yolo_conf` (`0.12`), `yolo_imgsz` (`640`).
  - **Domain Mappings & Thresholds:** `vehicle` (`"truck"`), `parts_by_vehicle` (`sedan`, `hatchback`, `truck`), `material`, `labels_by_mat`, `expect`, `pad` (`0.06`), `min_side` (`48`), `spec_v` (`210`), `spec_s` (`70`), `spec_frac` (`0.12`), `margin` (`0.15`), `top1` (`0.55`).
- **`Settings.torch_dtype`** (`@property`) — Returns `torch.bfloat16` when `dtype == "bfloat16"`, otherwise `torch.float32`.
- **`Settings.parts`** (`@property`) — Returns the ordered part list `parts_by_vehicle[self.vehicle]`.

---

### `Helper/pipelineModule/` — Context & Pipeline Orchestration

- **`PipelineContext`** (`Helper/pipelineModule/pipelineContext.py`, `@dataclass`) — Mutable state carrier (`settings`, `image_paths`, `images`, `files`, `models`, `damage_masks`, `part_boxes`, `records`, `verdicts`).
- **`_validate_vehicle(vehicle: str) -> Settings`** (`Helper/pipelineModule/pipelineHelper.py`) — Validates `vehicle` against `Settings().parts_by_vehicle`; raises `HTTPException(400)` if unsupported.
- **`run_inference_pipeline(ctx: PipelineContext) -> PipelineContext`** (`Helper/pipelineModule/pipelineHelper.py`, `async`) — Calls `load_models_driver`, runs `run_detection_driver` -> `run_localization_driver` -> `run_probing_driver` per image, calls `run_verdict_driver`, and runs `gc.collect()` between stages.
- **`_run_pipeline_sync(ctx: PipelineContext, persist_output: bool = True) -> PipelineContext`** (`Helper/pipelineModule/pipelineHelper.py`) — Calls `_ensure_models_loaded`, runs `asyncio.run(run_inference_pipeline(ctx))`, and writes `<output_dir>/verdicts.json` when `persist_output` is `True` and `output_dir` is set.
- **`_run_pipeline_job(job_id: str, ctx: PipelineContext, persist_output: bool = True) -> None`** (`Helper/pipelineModule/pipelineHelper.py`, `async`) — Marks job `running`, offloads `_run_pipeline_sync` via `asyncio.to_thread`, and updates `_JOBS` with `completed` or `failed`.

---

### `Helper/modelModule/modelHelper.py` — Singleton Model Loading

- **`Segment26`** (`class`, `head.Segment`) & **`Proto26`** (`class`, `block.Proto`) — Compatibility aliases registered onto `ultralytics.nn.modules.head` and `block` before `YOLO(...)` loads.
- **`load_qwen_vlm(settings) -> dict`** — Loads `AutoProcessor`, `AutoTokenizer`, and `AutoModelForImageTextToText` (`dtype`, `low_cpu_mem_usage=True`), plus `"ABCDE"` token IDs.
- **`load_yolo_damage(settings) -> YOLO`** — Downloads and loads `mitbersh/car-damage-segmentation` (`damage_segmentation.pt`).
- **`load_sam(settings) -> dict`** — Loads `facebook/sam-vit-base` `SamProcessor` and `SamModel` in `.eval()` mode.
- **`load_models_driver(ctx: PipelineContext) -> PipelineContext`** (`async`) — Sets `torch.set_num_threads(ctx.settings.cpu_threads)` and loads missing `"vlm"`, `"yolo"`, and `"sam"` into `ctx.models`.
- **`_ensure_models_loaded(settings: Settings) -> Dict[str, Any]`** — Thread-safe loader protected by `_MODEL_LOCK` populating singleton `_GLOBAL_MODELS`.

---

### `Helper/detectionModule/` — YOLO & SAM Detection

- **`yolo_damage(model: YOLO, bgr: np.ndarray, conf: float = 0.12, imgsz: int = 640) -> list`** (`yoloSamHelper.py`) — Runs CPU YOLO inference, builds boolean masks, and applies mask-IoU NMS (`IoU < 0.5`).
- **`get_sam_masks(sam_ctx: dict, pil_img, boxes: list) -> list`** (`yoloSamHelper.py`, `@torch.inference_mode`) — Refines YOLO boxes with SAM (`multimask_output=False`) and post-processes masks to original size.
- **`support(box: tuple, dmgs: list, mat: str, expect: dict) -> tuple`** (`yoloSamHelper.py`) — Returns `(frac_of_box_covered, conf, class_name, damage_id)` for the strongest valid YOLO/SAM mask overlap inside `box`.
- **`run_detection_driver(ctx: PipelineContext, view_idx: int, img) -> PipelineContext`** (`detectionHelper.py`, `async`) — Runs `yolo_damage` + `get_sam_masks` (falling back to YOLO masks on failure or >4x area expansion) and stores detections in `ctx.damage_masks[view_idx]`.

---

### `Helper/localizationModule/localizationHelper.py` — Part Localization

- **`_build_input(processor, model, image: Image.Image, text: str) -> dict`** — Formats a single-turn user image+text prompt via `apply_chat_template` and casts `pixel_values` to `model.dtype`.
- **`localize_parts(model_ctx: dict, image: Image.Image, parts: list, vlm_side: int, pad: float = 0.06, min_side: int = 48) -> list`** (`@torch.inference_mode`) — Prompts Qwen3-VL for normalized `0-1000` JSON boxes, parses with regex fallback, maps labels via `match_part`, scales/filters, and deduplicates (`IoU > 0.5`).
- **`run_localization_driver(ctx: PipelineContext, view_idx: int, img) -> PipelineContext`** (`async`) — Calls `localize_parts` and stores `(part, box)` pairs in `ctx.part_boxes[view_idx]`.

---

### `Helper/probingModule/` — Crop Probing & Glare Placeholder

- **`probe_crop(model_ctx: dict, bgr_crop, part: str, material: dict, labels_by_mat: dict, perms: int, crop_side: int) -> list`** (`probingHelper.py`, `@torch.inference_mode`) — Runs a multiple-choice visual probe over `perms` option permutations and returns averaged softmax probabilities.
- **`run_probing_driver(ctx: PipelineContext, view_idx: int, img) -> PipelineContext`** (`probingHelper.py`, `async`) — Crops each localized part, calls `probe_crop`, measures glare (`get_specular_mask`), checks YOLO `support`, re-probes glare-suppressed crops (`suppress_specular`), fuses verdicts, and appends records to `ctx.records`.
- **`glareHelper.py`** — Docstring-only placeholder (inline glare re-probing and YOLO fusion remain verbatim inside `run_probing_driver`).

---

### `Helper/verdictModule/verdictHelper.py` — Quorum Verdicts

- **`compute_quorum_verdicts(records: list, parts: list, material: dict, labels_by_mat: dict) -> dict`** — Picks best record per view per part and classifies into `DAMAGED`, `NEEDS REVIEW`, or `no damage flagged`.
- **`run_verdict_driver(ctx: PipelineContext) -> PipelineContext`** (`async`) — Calls `compute_quorum_verdicts`, writes `ctx.verdicts`, and prints per-part summaries.

---

### `Utils/` — File, Vision & Job Store Utilities

- **`_prepare_image(source) -> Image.Image`** (`Utils/fileUtils.py`) — Opens an image path/stream, converts to `"RGB"`, and thumbnails to `(1024, 1024)`.
- **`load_images_from_dir(base_dir: str, max_images: int = 0) -> Tuple[List[Image.Image], List[str]]`** (`Utils/fileUtils.py`) — Loads sorted image files from `base_dir` up to `max_images`.
- **`load_images_from_bytes(items: Iterable[Tuple[str, bytes]]) -> Tuple[List[Image.Image], List[str]]`** (`Utils/fileUtils.py`) — Validates and decodes `(filename, bytes)` upload payloads into `(images, filenames)`.
- **`shrink_image(img: Image.Image, max_side: int) -> Image.Image`** (`Utils/visionUtils.py`) — Bicubic downscales `img` so `max(width, height) <= max_side`.
- **`compute_iou(a: tuple, b: tuple) -> float`** (`Utils/visionUtils.py`) — Computes Intersection over Union for two `(x1, y1, x2, y2)` boxes.
- **`get_specular_mask(bgr: np.ndarray, spec_v: int = 210, spec_s: int = 70) -> np.ndarray`** (`Utils/visionUtils.py`) — Computes HSV glare mask.
- **`suppress_specular(bgr: np.ndarray, spec_v: int = 210, spec_s: int = 70) -> np.ndarray`** (`Utils/visionUtils.py`) — Replaces masked glare pixels (>=1% area) using a `31x31` median blur.
- **`match_part(label: str, parts: list) -> str`** (`Utils/visionUtils.py`) — Matches a VLM label against `parts` (exact, longest substring, or glass/window fallback).
- **`_set_job(job_id: str, **updates: Any) -> None`** (`Utils/jobStore.py`) — Thread-safe update helper for `_JOBS` under `_JOBS_LOCK`.
