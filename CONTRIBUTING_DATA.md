# Opt-In Dataset Contribution Guide

Thank you for helping improve **Vision OS Control**!

## How Multi-Subject Data Helps Each Model

1. **`GestureNet` (`--kind gestures` — highest leverage, highest privacy):**
   - Stores **only** 78-dimensional normalized MediaPipe hand skeleton vectors (`features: (N, 78)`) and 5 class labels (`idle_relaxed`, `pinch`, `fist_close`, `open_palm`, `peace`).
   - **Zero webcam photos or video frames** are stored.
   - Multi-person skeleton recordings immediately improve gesture robustness across different hand proportions, camera angles, and pinch styles.

2. **`PersonalGazeNet` (`--kind gaze` or `--kind all` — requires setup metadata):**
   - Gaze screen coordinates depend on each user's monitor diagonal, aspect ratio, and webcam mounting geometry (`camera_mount`), so raw multi-user `(eye, face, meta) -> screen_xy` data cannot simply be pooled directly into one regressor without hurt accuracy.
   - Instead, multi-subject gaze recordings include an anonymous `subject_id` and setup metadata (`camera_mount`, `screen_diagonal_inch`, `glasses`, `lighting`) so future training can pretrain a **shared eye/face feature backbone** paired with per-subject calibration or fine-tuned heads.
   - **Privacy note:** Gaze recordings contain 60x36 grayscale eye crops (`eye_a`, `eye_b`) and 64x64 grayscale face crops (`face`). Record and share gaze bundles only with explicit consent.

---

## Step-by-Step: Recording a Bundle Locally

Nothing is ever uploaded automatically. Everything stays under `data/contributions/` until you choose to inspect and share the `.zip`.

```bash
# Gestures only (~1 minute, zero images):
uv run vision contribute --kind gestures

# Both gaze + gestures (~4-5 minutes, includes head-motion sweep):
uv run vision contribute --kind all
```

During setup, you will be asked to:
1. Review the explicit local-recording consent summary and type **`I AGREE`** (anything else cancels without touching the camera).
2. Confirm anonymous setup metadata:
   - `--camera-mount`: `top_center`, `top_left`, `top_right`, `bottom`, `side`, `laptop_builtin`, `other`
   - `--screen-diagonal`: monitor diagonal in inches (e.g. `24.0`, `27.0`, `15.6`)
   - `--glasses`: `none`, `clear`, `tinted`
   - `--lighting`: `daylight`, `indoor_bright`, `indoor_dim`, `mixed`

When finished, Vision writes:
- `data/contributions/<subject_id>/manifest.json`
- `data/contributions/<subject_id>/gaze.npz` and/or `gestures.npz`
- `data/contributions/vision_contrib_<subject_id>.zip`

---

## Inspecting & Validating a Bundle

Before sharing (or after receiving a bundle from a volunteer), verify integrity, SHA-256 digests, schema, and consent metadata:

```bash
uv run vision inspect-contrib data/contributions/vision_contrib_<subject_id>.zip
```

---

## Archive & Schema Reference

### `manifest.json`
- `manifest_version`: `1`
- `metadata`: `subject_id` (random `subj_<hex>`), `consent_version`, `consent_accepted_utc`, `camera_mount`, `screen_diagonal_inch`, `screen_width`, `screen_height`, `glasses`, `lighting`, `os_platform`
- `files`: per-file `sha256`, `size_bytes`, `num_samples`, and stage/class breakdowns

### `gaze.npz` (schema v2)
- `eye_a`, `eye_b`: `uint8` `(N, 36, 60)` grayscale eye patches
- `face`: `uint8` `(N, 64, 64)` grayscale face patch
- `meta`: `float32` `(N, 14)` head-pose + MediaPipe + GazeNet features
- `target_xy`: `float32` `(N, 2)` normalized `[0..1]` screen coordinates
- `stage_ids`: `int32` `(N,)` (`0` = 6x4 static dots, `1` = smooth pursuit, `2` = head-motion sweep)
- `session_ids`: `int32` `(N,)`
- `screen_size`: `int32` `(2,)` `[width, height]`
- Contributor scalars (`subject_id`, `consent_version`, `camera_mount`, `screen_diagonal_inch`, `glasses`, `lighting`, `collected_at_utc`)

### `gestures.npz`
- `features`: `float32` `(N, 78)` normalized MediaPipe hand landmark features
- `labels`: `int64` `(N,)` class indices (`0..4`)
- `class_names`: `["idle_relaxed", "pinch", "fist_close", "open_palm", "peace"]`

> **Git Safety:** `data/*.npz`, `data/*.zip`, and `data/contributions/` are ignored in `.gitignore`. Never commit contributor recordings or personal `.npz` datasets to a public repository.
