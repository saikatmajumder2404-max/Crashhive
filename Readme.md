# CrashHive Backend API

Modular FastAPI service for vehicle damage detection combining **YOLO** segmentation, **SAM** mask refinement, and **Qwen3-VL** part localization + crop probing with cross-view quorum verdicts.

---

## Quick Start

```bash
pip install -r requirements.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Set `PRELOAD_MODELS=false` in `.env` or environment variables to skip loading models at startup and load lazily on the first inference request.

### Docker

```bash
docker build -t crashhive-api .
docker run -p 8000:8000 crashhive-api
```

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

1. **Startup / Model Preload (`lifespan` -> `_ensure_models_loaded`)**: When `PRELOAD_MODELS=true`, FastAPI loads Qwen3-VL, YOLO, and SAM once into `_GLOBAL_MODELS` under `_MODEL_LOCK`.
2. **Request Ingestion (`analyze_upload` / `analyze_fleet`)**: Validates `vehicle` against `Settings.parts_by_vehicle`, loads and caps images to `1024x1024` RGB (`file_utils`), and assigns a `job_id`.
3. **Worker Offload (`_run_pipeline_job` -> `_run_pipeline_sync`)**: Offloads CPU-heavy inference to a worker thread via `asyncio.to_thread` so `GET /health` and `GET /jobs/{job_id}` stay responsive.
4. **Detection & Refinement (`run_detection_driver`)**: Runs YOLO (`yolo_damage`), refines masks with SAM (`get_sam_masks`), and keeps YOLO masks when SAM fails or inflates >4x.
5. **Part Localization (`run_localization_driver`)**: Prompts Qwen3-VL (`localize_parts`) for normalized `0-1000` part bounding boxes, pads/scales to pixel coordinates, and deduplicates (`IoU > 0.5`).
6. **Crop Probing & Fusion (`run_probing_driver`)**: Classifies each part crop (`probe_crop`), re-probes glare-suppressed crops (`suppress_specular`) on reflective parts/highlights, and fuses VLM probabilities with YOLO/SAM overlap (`support`).
7. **Quorum Verdict (`run_verdict_driver`)**: Aggregates best record per view per part (`compute_quorum_verdicts`) into `DAMAGED`, `NEEDS REVIEW`, or `no damage flagged`.

---

## API Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns `{"status": "healthy", "version": "2.0.0", "models_loaded": bool}`. |
| `POST` | `/analyze/upload` | Multipart upload (`files`, `vehicle`, optional `sync`, `output_dir`). |
| `POST` | `/analyze` | Batch analysis from server directory (`base_dir`, `vehicle`, `max_images`, `output_dir`). |
| `GET` | `/jobs/{job_id}` | Returns job state (`queued`, `running`, `completed`, `failed`), `verdicts`, and `error`. |
| `GET` | `/verdicts` | Reads persisted `<output_dir>/verdicts.json` (defaults to `outputs`). |

---

## Function-by-Function Reference

### `api/main.py` — FastAPI Server & Job Orchestration

- **`InferenceRequest`** (`class`, `BaseModel`) — JSON body schema for `POST /analyze` (`base_dir: str`, `vehicle: str = "truck"`, `max_images: int = 0`, `output_dir: str = "outputs"`).
- **`InferenceResponse`** (`class`, `BaseModel`) — JSON response schema for `POST /analyze` (`status`, `message`, `output_dir`, `job_id`).
- **`_validate_vehicle(vehicle: str) -> Settings`** — Validates `vehicle` against `Settings().parts_by_vehicle`; raises `HTTPException(400)` if unsupported.
- **`_ensure_models_loaded(settings: Settings) -> Dict[str, Any]`** — Thread-safe loader protected by `_MODEL_LOCK`; calls `load_models_driver` once to populate `_GLOBAL_MODELS` with `vlm`, `yolo`, and `sam`.
- **`_run_pipeline_sync(ctx: PipelineContext, persist_output: bool = True) -> PipelineContext`** — Worker-thread helper; ensures models are loaded, executes `asyncio.run(run_inference_pipeline(ctx))`, and writes `<output_dir>/verdicts.json` when `persist_output` is `True` and `output_dir` is set.
- **`_set_job(job_id: str, **updates: Any) -> None`** — Updates job fields in `_JOBS[job_id]` safely under `_JOBS_LOCK`.
- **`_run_pipeline_job(job_id: str, ctx: PipelineContext, persist_output: bool = True) -> None`** (`async`) — Background task wrapper; marks job `running`, awaits `asyncio.to_thread(_run_pipeline_sync, ...)`, and records `completed` (`verdicts`, `records_count`) or `failed` (`error`).
- **`lifespan(_app: FastAPI)`** (`async`, context manager) — Runs at app startup; preloads `_GLOBAL_MODELS` in a thread when `Settings().preload_models` is `True`.
- **`analyze_fleet(req: InferenceRequest, bg: BackgroundTasks) -> InferenceResponse`** (`async`, `POST /analyze`) — Validates `vehicle` and `base_dir`, loads images via `load_images_from_dir`, registers a `queued` job, schedules `_run_pipeline_job`, and returns `InferenceResponse`.
- **`analyze_upload(bg: BackgroundTasks, files: List[UploadFile], vehicle: str = "truck", sync: bool = False, output_dir: Optional[str] = None)`** (`async`, `POST /analyze/upload`) — Validates `vehicle`, decodes uploaded bytes via `load_images_from_bytes`, and either executes inline (`sync=True`) via `asyncio.to_thread` or queues a background job (`sync=False`).
- **`get_job(job_id: str)`** (`async`, `GET /jobs/{job_id}`) — Looks up `job_id` in `_JOBS` under `_JOBS_LOCK` or raises `HTTPException(404)`.
- **`health_check()`** (`async`, `GET /health`) — Reports service status, API version `"2.0.0"`, and whether `{"vlm", "yolo", "sam"}` are loaded in `_GLOBAL_MODELS`.
- **`get_verdicts(output_dir: str = "outputs")`** (`async`, `GET /verdicts`) — Loads and returns JSON from `<output_dir>/verdicts.json` or raises `HTTPException(404)`.

---

### `config/settings.py` — Runtime & Model Configuration

- **`Settings`** (`class`, `BaseSettings`) — Pydantic v2 settings loaded from environment variables / `.env` (`case_sensitive=False`):
  - **Runtime & Paths:** `base_dir` (`""`), `output_dir` (`"outputs"`), `preload_models` (`True`), `cpu_threads` (`os.cpu_count() or 4`).
  - **Models & Sizing:** `model_id` (`"Qwen/Qwen3-VL-2B-Instruct"`), `dtype` (`"bfloat16"`), `max_images` (`0`), `vlm_side` (`512`), `crop_side` (`256`), `perms` (`1`), `yolo_conf` (`0.12`), `yolo_imgsz` (`640`).
  - **Domain Mappings & Thresholds:** `vehicle` (`"truck"`), `parts_by_vehicle` (`sedan`, `hatchback`, `truck`), `material`, `labels_by_mat`, `expect`, `pad` (`0.06`), `min_side` (`48`), `spec_v` (`210`), `spec_s` (`70`), `spec_frac` (`0.12`), `margin` (`0.15`), `top1` (`0.55`).
- **`Settings.torch_dtype`** (`@property`) — Returns `torch.bfloat16` when `dtype == "bfloat16"`, otherwise `torch.float32`.
- **`Settings.parts`** (`@property`) — Returns the ordered part list `parts_by_vehicle[self.vehicle]`.

---

### `core/context.py` — Pipeline State Container

- **`PipelineContext`** (`@dataclass`) — Mutable state carrier passed across all drivers:
  - Inputs: `settings`, `image_paths`, `images`, `files`, `models`.
  - Intermediate: `damage_masks` (`view_idx -> [(id, conf, cls, mask, box)]`), `part_boxes` (`view_idx -> [(part, box)]`).
  - Outputs: `records` (per-crop evaluations), `verdicts` (per-part final verdicts).

---

### `drivers/` — Pipeline Orchestrators

- **`run_inference_pipeline(ctx: PipelineContext) -> PipelineContext`** (`drivers/pipeline_driver.py`, `async`) — Master driver: calls `load_models_driver`, runs `run_detection_driver` -> `run_localization_driver` -> `run_probing_driver` for each view in `ctx.images`, runs `run_verdict_driver`, and calls `gc.collect()` between stages.
- **`load_models_driver(ctx: PipelineContext) -> PipelineContext`** (`drivers/model_driver.py`, `async`) — Configures `torch.set_num_threads(ctx.settings.cpu_threads)` and populates missing `"vlm"`, `"yolo"`, and `"sam"` entries in `ctx.models`.
- **`run_detection_driver(ctx: PipelineContext, view_idx: int, img) -> PipelineContext`** (`drivers/detection_driver.py`, `async`) — Converts `img` to BGR, detects regions with `damage_service.yolo_damage`, refines masks with `damage_service.get_sam_masks` (falling back to YOLO masks on error or when SAM mask is empty / >=4x YOLO area), and saves `(id, conf, class_name, mask, box)` to `ctx.damage_masks[view_idx]`.
- **`run_localization_driver(ctx: PipelineContext, view_idx: int, img) -> PipelineContext`** (`drivers/localization_driver.py`, `async`) — Calls `vlm_service.localize_parts` for `ctx.settings.parts` and saves `(part, box)` pairs to `ctx.part_boxes[view_idx]`.
- **`run_probing_driver(ctx: PipelineContext, view_idx: int, img) -> PipelineContext`** (`drivers/probing_driver.py`, `async`) — Iterates localized parts: crops BGR region, calls `vlm_service.probe_crop`, measures glare via `get_specular_mask`, computes YOLO support via `damage_service.support`, re-probes glare-suppressed crops (`suppress_specular`) on reflective materials/highlights, resolves final label (`intact`, `reflection`, `unsure`, `review`, `damage_dry`, `damage`), and appends a record to `ctx.records`.
- **`run_verdict_driver(ctx: PipelineContext) -> PipelineContext`** (`drivers/verdict_driver.py`, `async`) — Calls `verdict_service.compute_quorum_verdicts`, saves the result to `ctx.verdicts`, and logs per-part summaries.

---

### `services/` — Model Wrappers & Domain Logic

#### `services/damage_service.py`
- **`Segment26`** (`class`, `head.Segment`) & **`Proto26`** (`class`, `block.Proto`) — Compatibility aliases registered onto `ultralytics.nn.modules.head` and `block` so legacy YOLO segmentation checkpoints deserialize cleanly under `torch.load`.
- **`load_yolo_damage(settings) -> YOLO`** — Downloads and loads `mitbersh/car-damage-segmentation` (`damage_segmentation.pt`).
- **`load_sam(settings) -> dict`** — Loads `facebook/sam-vit-base` `SamProcessor` and `SamModel` in `.eval()` mode, returning `{"processor", "model"}`.
- **`yolo_damage(model: YOLO, bgr: np.ndarray, conf: float = 0.12, imgsz: int = 640) -> list`** — Runs CPU YOLO inference, extracts polygon (or fallback bbox) boolean masks, sorts by confidence, and applies mask-IoU NMS (`IoU < 0.5`).
- **`get_sam_masks(sam_ctx: dict, pil_img, boxes: list) -> list`** (`@torch.inference_mode`) — Feeds YOLO boxes as `input_boxes` to SAM (`multimask_output=False`) and post-processes masks back to original image dimensions.
- **`support(box: tuple, dmgs: list, mat: str, expect: dict) -> tuple`** — Evaluates all YOLO/SAM detections whose class is valid for `mat` (`expect[mat]`) and returns `(frac_of_box_covered, conf, class_name, damage_id)` for the strongest overlap inside `box`.

#### `services/vlm_service.py`
- **`load_qwen_vlm(settings) -> dict`** — Loads `AutoProcessor`, `AutoTokenizer`, and `AutoModelForImageTextToText` (`dtype`, `low_cpu_mem_usage=True`), precomputes token IDs for `"ABCDE"`, and returns `{"processor", "tokenizer", "model", "letter_ids"}`.
- **`_build_input(processor, model, image: Image.Image, text: str) -> dict`** — Formats a single-turn user image+text message via `apply_chat_template`, strips `token_type_ids`, and casts `pixel_values` to `model.dtype`.
- **`localize_parts(model_ctx: dict, image: Image.Image, parts: list, vlm_side: int, pad: float = 0.06, min_side: int = 48) -> list`** (`@torch.inference_mode`) — Prompts Qwen3-VL on a resized image for JSON `bbox_2d` (`0-1000`) and `label` entries, parses JSON with regex fallback, maps labels via `match_part`, pads and scales boxes to pixel coordinates, filters small boxes (`min_side`), and deduplicates (`IoU > 0.5`, max 2 per part).
- **`probe_crop(model_ctx: dict, bgr_crop, part: str, material: dict, labels_by_mat: dict, perms: int, crop_side: int) -> list`** (`@torch.inference_mode`) — Runs a multiple-choice visual surface probe over `perms` cyclic option permutations and returns averaged softmax probabilities aligned to `labels_by_mat[mat]`.

#### `services/verdict_service.py`
- **`compute_quorum_verdicts(records: list, parts: list, material: dict, labels_by_mat: dict) -> dict`** — Selects the strongest record per view per part, then classifies the part as `DAMAGED` (any strong `damage` view or `>= 2` `damage_dry` views), `NEEDS REVIEW` (single-view `damage_dry`, `review`, or `unsure`), or `no damage flagged` (with `reflection_votes`).

---

### `utils/` — Pure Helpers

#### `utils/file_utils.py`
- **`_prepare_image(source) -> Image.Image`** — Opens an image path or stream, converts to `"RGB"`, and thumbnails in place to `(1024, 1024)`.
- **`load_images_from_dir(base_dir: str, max_images: int = 0) -> Tuple[List[Image.Image], List[str]]`** — Loads sorted `.png`, `.jpg`, `.jpeg`, `.bmp`, and `.webp` files from `base_dir` (capped at `max_images` when `> 0`).
- **`load_images_from_bytes(items: Iterable[Tuple[str, bytes]]) -> Tuple[List[Image.Image], List[str]]`** — Validates and decodes `(filename, bytes)` upload payloads into `(images, filenames)`; raises `ValueError` for empty streams, invalid images, or empty input lists.

#### `utils/vision_utils.py`
- **`shrink_image(img: Image.Image, max_side: int) -> Image.Image`** — Bicubic downscales `img` so `max(width, height) <= max_side` (preserving >=32 px minimum edge).
- **`compute_iou(a: tuple, b: tuple) -> float`** — Computes Intersection over Union for two `(x1, y1, x2, y2)` bounding boxes.
- **`get_specular_mask(bgr: np.ndarray, spec_v: int = 210, spec_s: int = 70) -> np.ndarray`** — Returns boolean glare mask from HSV thresholds `((V > spec_v) & (S < spec_s)) | (V > 245)`.
- **`suppress_specular(bgr: np.ndarray, spec_v: int = 210, spec_s: int = 70) -> np.ndarray`** — If specular mask covers `>= 1%` of pixels, replaces masked pixels with a `31x31` `cv2.medianBlur`.
- **`match_part(label: str, parts: list) -> str`** — Matches a raw VLM part label against `parts` (exact match, longest substring match, or `"glass"`/`"window"` -> `"front door glass"`).

---

## Tests

```bash
PRELOAD_MODELS=false python -m unittest discover -s tests -v
```
