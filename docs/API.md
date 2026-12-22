# AIML-FIS REST API Reference

Base URL: `http://localhost:8000` (interactive OpenAPI docs at `/docs`, ReDoc at `/redoc`).

## Security & Limits
- Max upload size: `20 MB` (configurable via `MAX_UPLOAD_SIZE_MB`)
- Max image pixels: `40,000,000` (pixel-bomb safeguard)
- Allowed formats: JPEG, PNG, WebP, BMP, TIFF (verified via Pillow magic-byte header decode)
- Rate limit: `90` requests / 60s per client IP (sliding window)
- Auth: HS256 JWT bearer token (`/api/auth/login` or `/api/auth/register`)

## Core Forensic Endpoints

### `POST /api/analyze`
Multipart upload (`file`, optional `threshold` float in `[0.05, 0.95]`, optional `use_tta` bool).
Returns complete JSON record including authenticity verdict (`authentic` / `manipulated` / `uncertain`), manipulation category probabilities, tri-map pixel percentages, OOD energy score, whole-image warning flag, connected-component bounding boxes, forensic signal stats, EXIF summary, and layer URLs.

### `POST /api/analyze/batch`
Multipart upload (`files` up to 12 images, optional `threshold`). Runs asynchronously in a background thread and returns `{ batch_id, status, total_files }`. Poll progress via `GET /api/batch/{batch_id}`.

### `GET /api/analysis/{id}`
Retrieve full analysis JSON by case ID.

### `GET /api/analysis/{id}/mask?layer=<name>`
Stream PNG visualization layer. Supported `layer` values:
- Localization: `original`, `mask`, `prob` (lossless 8-bit raw probabilities), `heatmap`, `overlay`, `trimap`, `confidence`, `ground_truth` (eval samples only)
- Forensic signals: `ela`, `fft`, `srm`, `noise`, `dct`, `cfa`
- Explainable AI (distinct from mask): `gradcam`, `attention`

### `GET /api/analysis/{id}/report`
Generate and download a multi-page ReportLab PDF forensic report with embedded visual evidence, SHA-256 chain-of-custody hash, region table, and explicit probabilistic limitations notice.

### `GET /api/analyses`
Query params: `search`, `authenticity` (`all`/`manipulated`/`uncertain`/`authentic`), `manipulation_type`, `limit`, `offset`.

### `DELETE /api/analysis/{id}`
Remove database record and persisted visualization artifacts.

## Model, Research & Evaluation Endpoints
- `GET /api/model/metrics` — Actual measured benchmark, ablation, cross-dataset, per-category, and robustness evaluation JSON.
- `GET /api/model/version` — Active checkpoint name, architecture, backbone, device, SHA-256 digest, optimal threshold.
- `GET /api/datasets/info` — Verified public benchmark registry + live local dataset audit report.
- `GET /api/samples` — Indexed held-out evaluation samples (with verified ground-truth masks).
- `POST /api/samples/{sample_id}/analyze` — Trigger live inference on a held-out evaluation image retaining its GT mask for comparison.
- `GET /api/qualitative/{filename}` — Serve real qualitative & failure-case comparison strip images.

## Auth, Admin & Health
- `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/me`
- `GET /api/admin/overview`, `POST /api/admin/models/activate`, `GET /api/admin/logs`
- `GET /api/health`
