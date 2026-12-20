# Dataset metadata dictionary

Keep one row per image in `metadata.csv`. Use pseudonymous IDs and avoid names, serial numbers, faces, or other sensitive content unless explicitly authorized.

| Column | Meaning |
|---|---|
| `image_id` | Stable unique pseudonymous image key |
| `relative_path` | Path relative to category root |
| `factory_id` | Pseudonymous site identifier |
| `product_category` | Product family, consistently coded |
| `product_id` | Pseudonymous physical-item key, if available |
| `batch_id` | Pseudonymous production batch/lot |
| `capture_time` | ISO 8601 timestamp or approved coarsened period |
| `label` | `normal` or `defective` |
| `defect_type` | Controlled vocabulary; empty for normal |
| `mask_path` | Relative binary PNG path; empty only when no mask is available |
| `camera_id` | Pseudonymous camera identifier |
| `lighting_id` | Lighting configuration identifier |
| `review_status` | `unreviewed`, `verified`, or `adjudicated` |
| `annotator_id` | Pseudonymous annotator identifier |
| `split` | `train`, `validation`, or `test`, assigned by group not random image |

Normal samples use an all-zero mask where pixel metrics are computed. Missing annotations must remain missing, not be silently treated as zero masks.
