# AGENTS.md — dataset-deviser

Turn a character, style, or concept into a ready-to-train LoRA dataset. One reference image becomes ~24 consistent shots (character) or 18 shots (concept) across angles, poses, and settings. Output is a flat folder (`NN.png` + `NN.txt`) that drops straight into any trainer (ai-toolkit / kohya / OneTrainer / …), plus a generated training config. Gradio UI + Typer CLI, Python 3.10+, local or cloud backends per stage.

**Deep reference: `docs/ARCHITECTURE.md` (read it before pipeline/stage/backend changes)**

## Current state

_Last verified: 2026-12-24_

- **Status:** in active development; main is v0.24.1 (0.23.1 shipped inside v0.24.0 and was never tagged on its own). **Every version bump must ship a GitHub Release** or the in-app update check never fires. The project was renamed twice (lora-dataset-studio → lora-distillery → dataset-deviser); older references under the previous names are stale.
- **Works:** all five stages end to end (preprocess → generate & curate → caption → export → train config); the three dataset types (character, style, concept) with their own shot plans and caption framing; local and cloud paths for every stage; gallery curation with selection carried forward between stages, including shift-click range select; advisory dedupe, quality flags and caption lint; trainer configs for ai-toolkit (incl. SDXL), kohya sd-scripts, musubi-tuner, Fizgig and OneTrainer; opt-in private Hugging Face publish. Since 0.15.0: per-image fault isolation in ① (one bad source never ends the batch), a cooperative ⏹ Stop across ①/②/③ with documented resume paths, translated ComfyUI failures (missing node, bad input, unreachable server) and an in-app 🩺 setup check. Since 0.15.1: a ② **shot style** (default = keep the reference's own medium; eight presets + custom text) threaded into both prompt builders, the CLI, ④ metadata and ⑤'s sample prompt, a final-prompt preview, and a prev/next/save-and-next caption editor with the image on screen. Since 0.16.0: **one name box and one trigger box in the header** that ②/③/④/⑤ all read (they used to be per-tab and went stale), ④ stating the pair it stamped, an opt-in ④ **hand-off to [Idiot LoRa Builder](https://github.com/Fablestarexpanse/Idiot-Lora-Builder)** (writes its `.lora-studio/ratings.json` so its grid opens pre-triaged — nothing is launched), a ⑤ advisory when the dataset can't fill the training resolution, every bundled ComfyUI model filename overridable from `.env`, and a `cli build` preflight for the local engine. Since 0.17.0: the local ② engine is **Qwen-Image 2.1** (plain-English prompts shared with Gemini, ~26 s/shot, `LDS_QWEN21_*` filenames) instead of Qwen-Image-Edit 2511 + the Multiple-Angles LoRA, whose graph stays in `studio/comfy_workflows/legacy/`; a dead ComfyUI mid-batch now fails one shot, not the run. Since 0.17.1: the UI port is chosen by `_pick_port` in `app.py` — 7861 if bindable, else an OS-assigned free port (Windows reserves a ~500-port block around 7861), or `LDS_PORT` to pin one. Since 0.17.2: `comfy_api.upload_image` downscales a source over 90 MB before upload (ComfyUI answers 413 above its 100 MB `--max-upload-size`). Since 0.17.3: the cloud image model defaults to **`auto`** (Google shut down the `-preview` ids on 2026-06-25; `resolve_image_model` picks from the cached live list, Nano Banana 2.1 first), Groq captions use `qwen/qwen3.8-27b` (key `groq-qwen`, old key aliased), every API image goes through `config.api_image` (true mime, size cap), musubi commands include the cache steps and the per-architecture network module, ai-toolkit gains Qwen-Image 2.1 and a correct Krea 2 (Raw) preset and keeps every checkpoint, ① applies EXIF rotation, no longer 4x-upscales large JPEGs, and can jump a busy ComfyUI queue like ② (`--front` on `preprocess`/`build`). Since 0.18.0: ⑤ counts **epochs** (one checkpoint and one sample set each) with auto repeats sized to a step target and a live exposure line; every config ships a `validation/` pack (8 fixed prompts at seed 42, `validation.md`, a per-epoch score sheet); **Fizgig** is a ⑤ target (Krea 2 / Qwen Image 2.1 / Klein); ① stamps a `dd_source` provenance PNG chunk so ⑤ names upscaled sources and ④ knows real photos; ④ can hold out N real photos in a `-heldout` sibling as a likeness test. Since 0.18.1: a ⑤ optimizer dropdown, AdamW8bit by default, Prodigy (lr 1.0, its diffusion args) for ai-toolkit/musubi/kohya; Fizgig stays AdamW8bit. Since 0.19.0: ① training copies **keep their background** and the isolated copy goes to `prepped/refs/` for ② only (angle re-isolation is its own ② option, off); a header **identity policy** for characters (Identity only varies outfits and captions clothing; Signature costume keeps the outfit out of captions); four framing tiers in the shot plan and a ② coverage line with a dominance warning; a cut-off-reference warning; ② near-duplicate finder and primary-reference preview, ④ burst grouping; local ② sends several references (`LDS_QWEN21_MAX_REFS`, default 1) at `LDS_QWEN21_RESOLUTION` (1536); Gemini gets a per-shot aspect and a reference cap; an opt-in **anchor shot**; SAM3 load errors name a stale `HF_TOKEN`. Since 0.20.0: a **⚡ Quick build** tab (first tab: drop images, name, Cloud or Local, trainer; Build runs ①→②, untick, Finish runs ③→④→⑤) and `cli build` share `pipeline.build_start`/`build_finish`, and `cli build` writes ⑤ configs with `--trainer/--model`; a failed isolation keeps the photo and gives ② the whole image; builtin SAM3 retries `person` on real photos; a ComfyUI job's timeout no longer runs while it waits in the queue; `HUGGINGFACE_API_KEY` stands in when there is neither an `HF_TOKEN` nor an `hf auth login`; a caption that opens with the name in another case (`Ann` for trigger `ann`) now opens with the trigger's exact casing; `cli build` and Quick build Finish show ⑤'s undersized/upscaled warnings. Since 0.20.1: `.jfif` sources are listed (exported and uploaded as `.jpg`), ④ re-encodes BMP/TIFF to PNG because ai-toolkit silently skips them, and `validation.md` ends with a LoRA-strength sweep. Since 0.21.0 (security): **Gradio 6.30** (the `<6` cap is gone; the 6.20 stuck-overlay bug does not occur on 6.30), dependency floors raised past known CVEs, every `launch()` argument in `app.LAUNCH_KWARGS` (a Host check against DNS rebinding, `.env` in `blocked_paths`, Gradio 6 run history off), Pillow limited to the PNG/JPEG/WebP/BMP/TIFF decoders, and a fix for Gradio's broken SemiBold font. Also fixed: Quick build Finish and `cli build` now use the saved Custom endpoint captioner (it failed with "no endpoint URL"; `cli build` checks it before generating), an untouched Textbox no longer reaches handlers as None under Gradio 6, and the test suite no longer overwrites `.cache/user_settings.json`. Since 0.22.0: the default local ② model is **Fibo 2.0 Edit Turbo** (engine `comfyui`, `fibo2_edit.json`, 4 MP with ScaleROPE, INT8 attention on CUDA, `LDS_FIBO2_*`); Qwen-Image 2.1 stays as engine `comfyui-qwen21`; the cloud default is unchanged. `LDS_LOCAL_MAX_REFS` replaces `LDS_QWEN21_MAX_REFS` (old name still read); a missing local model fails before the first shot and names the other one; unknown engine keys are refused instead of falling back to Gemini; doctor and the preflight check only the chosen local model's files; a bare model filename finds the file in a subfolder. From the krea2 pipeline: three close-ups turn the head (three-quarter, right and left profile), the character validation pack has a close-profile prompt, captions never state absences, and the Fizgig Krea 2 preset is rank 32 / 12 epochs with repeats sized to about 800 steps. Since 0.22.1 (audit): Quick build Finish and `cli build` save each caption as it arrives (a mid-batch failure used to lose them all); a timed-out ComfyUI job is no longer re-queued; HF publish leaves `metadata.json`, configs, `validation/` and `.lora-studio/` (absolute local paths) off the Hub; Gradio 6.32 floor and Pillow 13 on Python 3.11+; CI covers Python 3.13. Since 0.23.0 (audit + krea2 lessons): one refused image (a Gemini `PROHIBITED_CONTENT` block) no longer ends a caption batch or blocks its resume, and Quick build Finish and `cli build` export around it; three failures in a row still stop; captions have absence clauses ("not a drawing", "no visible clothing") stripped and get a "The image is black and white." sentence on B&W/sepia shots (not for style sets); ② catches any per-shot error; the export zip leaves the same local-path files out as HF publish; the ai-toolkit Krea 2 preset is rank 32, lr 2e-4, EMA 0.99, cached text embeddings and `trigger_word`, and both Krea 2 presets aim at 2000 steps (a model preset can carry its own step target); Fizgig Krea 2 adds per-image LR and loss logging; the "surprised" close-up is a calm neutral one. Since 0.23.1 (audit): ④ export (UI and CLI) and HF publish name any image whose EXIF carries a GPS location (`package.gps_warning`; a warning, not a strip), and the UI publish result keeps `publish_dataset`'s warnings (GPS, an already-public repo) that used to only flash on the progress bar. Since 0.24.0: a character **face-likeness check** (`studio/faces.py`, OpenCV YuNet + SFace, models from HF on first use) flags drifted shots in ②, and Quick build and `cli build` leave them out; ③ makes **face close-up crops** (`face-*.png`, selected for captioning) and ④ can pick only them; ③ has folder-wide caption **find & replace** with preview and undo (`.caption-backup/`); the CLIP 77-token count is exact when the tokenizer loads; ② flags Gemini's **sparkle watermark**; ⑤ adds a **OneTrainer** target (Krea 2), ai-toolkit **MOSS-Image** and **MiniMax H3** presets, and an opt-in **Attention layers only** toggle; random outfits name shoes (the model copied the reference's pair into every shot); concept back, side, high, low, wide and in-use views are reworded for Fibo (each was failing), and detail and close are cropped from what Fibo draws (`pipeline.LOCAL_CROPS`); Quick build's steps are numbered and Finish stays off until Build has shots. Since 0.24.1 (audit): the zip and HF publish hold only images, captions, `metadata.jsonl` and readmes (`package.shared_files`, an allowlist; `onetrainer.json` and `.caption-backup/` used to leak), with PNG text chunks removed (a ComfyUI PNG carries its whole graph); no image goes to an API with EXIF, XMP or text chunks, and small rotated photos are sent upright; OpenAI-compatible captioners retry 5xx and show the provider's error, and an empty or thinking-only reply is a failure, not a caption; a refused Gemini image names its reason; regenerating a shot renames its old caption and face crop to `.old`; doctor and the filename check read ComfyUI's newer COMBO shape; the stale model cache works offline; the CLI prints one-line errors and refuses unknown `--captioner`/`--model` keys.
- **In progress:** nothing half-built on main. The phased LoRA best-practice update (0.17.3-0.20.0) is complete. The attention-only toggle shipped off by default in 0.24.0; turning it on for a preset waits for an A/B (ARCHITECTURE.md, Future ideas).
- **Known gaps / next steps:** Auto's model order (`IMAGE_MODEL_PREFERENCE`, Nano Banana 2.1 then Pro) rests on one A/B subject — see ARCHITECTURE.md; the local defaults (Fibo at 4 MP, one reference, anchor off) likewise rest on one A/B subject, and Fibo is checked on photos and one anime set only (painted and 3D untested). Otherwise pick up from `docs/ARCHITECTURE.md` → "Future ideas" / "Deferred", and read its *Maintainer principles* before changing anything; Python 3.10 installs stay on Pillow 12.3 (Pillow 13 needs 3.11+; the decoder allowlist is the mitigation); training is never launched for you and is not planned to be; the default export `output_root` writes into the repo root, so a smoke-test export leaves an untracked dataset folder to delete before committing.
- **Deep docs:** `docs/ARCHITECTURE.md` (module map, stage and backend detail, gotchas, backlog — the deep reference), `docs/comfyui-setup.md`. Worklogs under `docs/` are gitignored and local-only by design.

## Architecture in 60 seconds

- **Five-stage pipeline:** ① Preprocess → ② Generate & curate → ③ Caption → ④ Export → ⑤ Train config. Each stage is standalone — run them in order or jump to any one.
- **Three dataset types:** Character (identity trigger, 24 generated shots), Style (aesthetic trigger, bring-your-own images), Concept (object/idea trigger, 18 generated shots). Each retunes the shot plan, caption framing, and defaults.
- **Local OR cloud per stage.** Every step has a free/private local path AND a no-GPU cloud path. Mix and match: generate on cloud, caption on GPU, or reverse.
- **Multiple backends:** ComfyUI (generation, preprocessing), built-in SAM3 (isolation), ONNX booru tagger (WD + e621), Qwen3-VL-8B / JoyCaption / NSFW finetune (local captioning), Gemini Flash / Groq (cloud captioning), LM Studio / Ollama / any OpenAI-compatible endpoint.
- **Curate by clicking.** Toggle shots from the gallery with ✅/⬜ marks. Selection carries through stages: what you keep in ② is what ③ captions, and what ③ captions is what ④ preselects.
- **Trainer configs:** Generated for ai-toolkit (incl. SDXL), kohya sd-scripts, musubi-tuner, Fizgig, OneTrainer, plus a validation pack. Training is NEVER launched for you — configs are shown, you run them.
- **Honest by design.** No telemetry, no upsell. Cloud calls bill YOUR key; this tool takes no cut.

## Layout

| File / Directory | Purpose |
|------------------|---------|
| `app.py` | Gradio UI — thin wiring over stage functions (⚡ Quick build + 5 stage tabs) |
| `cli.py` | Typer CLI — one subcommand per stage + `build`, `doctor`, `keys`, `custom-endpoint` |
| `setup.bat` / `setup.sh` | One-time install: Python gate, venv, GPU/CPU torch, requirements, ONNX, keys, doctor |
| `start.bat` / `start.sh` | Launch the UI |
| `studio/` | Core modules: env_keys, doctor, config, pipeline, preprocess, isolate, jobs (stop token), shot_style, tagger, dedupe, quality, faces, caption_lint, caption_replace, handoff, hf_publish, captioner, etc. |
| `tests/` | pytest test suite |
| `docs/` | Architecture (deep reference), images, worklogs |

## Build / test / run

```bash
# One-time setup (installs venv, torch, requirements, ONNX, configures keys)
setup.bat        # Windows
./setup.sh       # Linux/macOS

# Launch the UI
start.bat        # Windows
./start.sh       # Linux/macOS

# Run tests
pytest

# Lint
ruff check .

# CLI usage
python cli.py --help
python cli.py doctor
python cli.py keys --setup
```

## Conventions & gotchas

- Python >=3.10. Gradio >=6.32, <7. Dependency floors in `requirements.txt` are security floors (setup installs without `-U`); run `pip-audit -r requirements.txt` before a release.
- Every `demo.launch()` argument lives in `app.LAUNCH_KWARGS`; `tests/test_launch_security.py` pins the localhost bind, Host check, `.env` block and run-history-off. Never add `share=True`.
- torch + torchvision installed separately by setup scripts (CUDA/CPU/macOS specific).
- `studio/env_keys.py` is the ONE implementation of reading/editing .env API keys. Per-shell versions were replaced.
- Caption encoding: `read_caption()` uses utf-8-sig + errors=replace (forgiving sidecar read).
- ONNX tagger: WD (Danbooru) and Z3D (e621) via one code path, differing only in tag file + category schemes.
- Dedupe is advisory (perceptual dHash, numpy-only) — surfaced in export preview, Hamming distance is a slider.
- Quality flags (blur, exposure, contrast) are advisory — surfaced in curate/export views.
- Caption lint is pure string logic (no tokenizer) — estimate_clip_tokens() is a best estimate.
- Batch stages isolate per-item failures and return them as data; only "nothing happened at all" raises `gr.Error` (it discards outputs, including the Log). Toast text is plain — no markdown.
- ⏹ Stop is cooperative and checked *between* items; every stage calls `JOB.start()` first, and the Stop button must stay `queue=False`.
- Bundled ComfyUI workflows are core-nodes-only, so an unknown node means an out-of-date ComfyUI — `comfy_api` preflights node classes and translates rejection bodies.
- `tests/conftest.py` autouse fixture repoints the output roots at tmp; without it the suite writes real folders into `runs/`. It also pins the CLIP tokenizer to the offline fallback so the suite never downloads.
- Face checks (`studio/faces.py`) are advisory and characters-only: `check_shots` returns `{}` on any failure, never raises. `opencv-python-headless` is a core dependency, imported lazily.
- ② prompts never hard-code a medium — it comes from `studio/shot_style.py` (default: keep the reference's). Never write "photorealistic"/"hyperrealistic"; a test bans them from every generated prompt. The local prompt never carries a negation ("without", "do not", a named prop): Qwen-Image 2.1 draws what it is told not to; a test bans it.
- Re-value a Gradio dropdown with `gr.update(value=…)`, not `gr.Dropdown(value=…)` — the constructor form re-validates against the ORIGINAL `choices` and can silently drop the value.
- The dataset **name and trigger are single header components** (`project_name`/`project_trigger`); every stage is wired straight to them. Never reintroduce a per-tab copy, and never mirror components per keystroke — Gradio's unqueued `.input` replies land out of order and settle on a prefix of what was typed.
- Every model filename in a bundled ComfyUI template must be reachable from `comfy_api._MODEL_INPUTS` (plus a setting in `config.py` and a line in `.env.example`) — a test enforces it. Un-mapped means the user can't fix it in `.env` and `doctor` can't check it.
- HF publish is opt-in, private by default, requires HF_TOKEN.
- The ④ Idiot LoRa Builder hand-off writes *their* schema — keys relative/forward-slashed, values only `good`/`needs_edit` (anything else silently degrades to "none" on their side). Never overwrite an existing `ratings.json`, and never launch another program.

## Security

This file is **public-safe by default**. Never add local paths, credentials, API keys, personal data, infrastructure details, or subscription info.

Before pushing: `pwsh scripts/check-agents-md.ps1 AGENTS.md CLAUDE.md` — must exit 0.

**API keys are managed via `cli.py keys` or the .env file.** Never commit .env or hardcode keys.

Deep architecture, stage details, backend specifics, and gotchas: `docs/ARCHITECTURE.md`.

## Maintenance

**Update rule:** When you change the architecture, build/test commands, or conventions, update this AGENTS.md in the same commit. Keep under 200 lines. Link to `docs/ARCHITECTURE.md` for detail.

**CLAUDE.md:** One-line shim: `@AGENTS.md`.

**New-repo rule:** Create AGENTS.md in the first session a new repo is worked on.

**No-overlap rule:** Explanatory prose lives in one file. AGENTS.md = agent-facing summary; `docs/ARCHITECTURE.md` = deep reference. Identical build/test/run commands may be restated verbatim. Explanatory prose must not be duplicated — link instead.
