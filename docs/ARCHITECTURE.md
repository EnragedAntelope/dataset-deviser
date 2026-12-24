# Architecture

Version: 0.21.0

```
app.py                  Gradio UI — thin wiring over the stage functions (⚡ Quick
                        build + the 5 stage tabs).
                        Owns the click-to-pick gallery helpers (_picker_*,
                        _PICKER_SCRIPT/PICKER_IDS — the only browser-side code in the
                        project) and the selection carried ②→③→④; see the
                        selection-flow section
cli.py                  Typer CLI — one subcommand per stage + `build` for all four,
                        plus `doctor` (install self-check), `keys` (view/set the .env
                        API keys — what setup.bat/setup.sh call), and
                        `custom-endpoint` (view/set the custom OpenAI-compatible
                        captioner without the UI — see the CLI/UI parity gotcha)
setup.bat / setup.sh    One-time install: Python version gate, venv, GPU-or-CPU torch,
                        requirements, ONNX Runtime, then `cli.py keys --setup` and
                        `cli.py doctor`. Deliberately thin — see the shell gotchas
start.bat / start.sh    Launch the UI, and explain a non-zero exit instead of vanishing
studio/
  env_keys.py           The ONE implementation of reading/editing the .env API keys:
                        KEY_SPECS (what each key unlocks / where to get it),
                        read_env(), set_managed_key() (in-place update, newline-safe,
                        lands on the LDS_-alias spelling if that is the one in use),
                        mask(), key_status(). Replaced the per-shell versions in
                        setup.bat/setup.sh — see the shell gotchas
  doctor.py             Install self-check behind `cli.py doctor`: Python version,
                        required imports, torch/onnxruntime, ComfyUI reachability,
                        configured model filenames against ComfyUI's own list (via
                        `comfy_api.load_template`, reachable-only), and masked key
                        status naming what each missing key blocks. Every check
                        takes its inputs as parameters, so it is unit-tested
  config.py             Settings (env/.env overridable), captioner registry with
                        per-model prompt templates, engine/price tables. Also the two
                        dataset-folder-convention primitives: list_images() and
                        read_caption() (forgiving sidecar read — utf-8-sig +
                        errors=replace; see the caption-encoding gotcha). Owns the
                        DATASET_TYPES = (character|style|concept) constant and
                        CaptionerSpec.prompt_for(style, dataset_type, sparse):
                        character returns the tuned per-model templates verbatim;
                        style/concept COMPOSE their instruction from a per-type
                        framing clause + the prose/tags/e621 format directive (no
                        stored per-type templates — see the compose-not-store gotcha).
                        Also the cloud-error seam shared by the captioner and the
                        Gemini engine: api_status_code() / is_transient_api_error()
                        (which statuses are worth retrying) / friendly_api_error()
                        (one readable sentence instead of a raw JSON error body), and
                        gemini_client() (the ONE google-genai client factory — filters
                        the SDK's misleading dual-key warning, see the Gotcha)
  pipeline.py           Stage orchestration: preprocess_sources(), generate_shots().
                        Both isolate per-item failures (one bad image never ends the
                        batch) and honour the cooperative `should_stop` token.
                        build_start() (①→②) and build_finish() (③→④→⑤) are the one
                        full-build path behind `cli build` and ⚡ Quick build
  jobs.py               Cooperative cancellation: JobControl (a threading.Event stop
                        flag) + should_stop_now(). Checked BETWEEN items by the three
                        batch loops; UI-free so the CLI and tests drive it directly
  preprocess.py         Restore (comfyui|basic|auto) + resize, stamping a `dd_source`
                        provenance PNG chunk. The training copy keeps its background;
                        with isolation on, the cut-out (optionally tightened / alpha)
                        goes to `refs/` as ②'s reference only, and `cut_off` records a
                        subject touching the bottom edge. Atomic: any failure deletes
                        both outputs. failed_report() turns a failure into data
  isolate.py            Subject isolation: builtin SAM3 (transformers) | comfyui.
                        crop_to_content() tightens the isolated (subject-on-white, or
                        subject-with-alpha) image to the subject's bounding box (opt-in,
                        both backends); touches_bottom() is the cut-off check. alpha_cutout
                        composites onto transparency instead of white — builtin backend
                        only, see the Gotcha
  tagger.py             ONNX booru-tagger backend: canonical tags straight from
                        image features — WD (Danbooru) and Z3D (e621) via one code
                        path, differing only in tag file + category SCHEMES. Pure
                        select/format logic is I/O-free (unit-tested); onnxruntime +
                        hub download are lazy. The "wd_tagger" captioner backend.
                        Opt-in extras: select_rating() appends the top rating tag
                        (Danbooru cat 9), format_tag(keep_underscores=) keeps raw
                        booru tokens
  dedupe.py             Advisory near-duplicate detection (perceptual dHash,
                        numpy-only) surfaced in the ④ export preview and ②'s "Find
                        near-duplicates"; the Hamming distance (default 5) is a ④
                        slider. find_bursts() groups photos taken seconds apart
  quality.py            Advisory sharpness (blur) + exposure/contrast flags
                        (dark/bright/low-contrast) for the curate/export views,
                        plus sparkle() for Gemini's corner watermark (cv2, lazy)
  faces.py              Face likeness to the references (YuNet + SFace via cv2,
                        lazy; check_shots never raises) and face close-up crops
                        (write_face_crops: variety slots, dedupe, face-*.png)
  caption_replace.py    Folder-wide caption find & replace: plan / apply (backup
                        in .caption-backup first) / undo_last
  caption_lint.py       Advisory caption analysis (pure string logic): health lint
                        (empty/short/trigger-missing/identical/over-CLIP-77-tokens) +
                        tag-frequency / near-ubiquitous-tag report for tag datasets.
                        clip_tokens() is exact via the CLIP tokenizer, else the
                        tokenizer-free estimate_clip_tokens();
                        folder_caption_kind() (tags|prose) drives the ④→⑤ sanity
                        check. Surfaced after ③ and in the ④ preview; CLI `lint`
  hf_publish.py         Optional, opt-in publish of a dataset folder to the HF Hub
                        (private by default; write HF_TOKEN; huggingface_hub lazy)
  captioner.py          Captioner backends (transformers | gemini | openai-compat |
                        wd_tagger), caption finalization, standalone caption_folder().
                        caption()/caption_images()/caption_folder() thread
                        dataset_type + sparse (Style-only) into prompt selection and
                        finalize_caption(style=, dataset_type=). Also: model_override
                        (Gemini picker), spec_overrides (custom endpoint), apply_affixes
                        (prefix/suffix), drop_blacklisted_tags (drop-list),
                        merge_tagger_overrides (③ tag controls), skip_existing.
                        caption_images(on_item=) fires per finalized caption so the
                        caller can persist it immediately — see the partial-batch
                        gotcha; the gemini backend retries transient statuses with
                        backoff (GEMINI_RETRIES / GEMINI_BACKOFF_S)
  package.py            Dataset export (NN.<ext>/NN.txt + metadata.json + metadata.jsonl
                        + README.txt); records dataset_type, a detected caption_style,
                        ① provenance and held-out photos in metadata.json; `holdout=N`
                        copies the N largest real photos to `<dataset>-heldout/`;
                        zip_dataset() bundles a folder into a .zip; shared_files() is
                        what a zip or an HF publish may contain;
                        resolve_export_items() classifies candidates by caption sidecar
                        state (ready/empty/missing) — shared by the UI gate and the CLI
  shot_style.py         The medium ②'s prompts ask for: SHOT_STYLES (match |
                        photographic | anime | comic | illustration | painting |
                        render3d | lineart | custom) + resolve(). Pure data +
                        one resolver; each style carries a full `cloud` sentence
                        (both engines' prompts end with it) and a
                        `sample_lead` for ⑤. Default `match` PRESERVES the
                        reference's own medium — see the three gotchas
  shotplan.py           Shot plans + Shot model. default_plan() = Character (curated 24:
                        angles, poses, emotions, settings + outfit); concept_plan() =
                        Concept (18: 10-angle turnaround, framing/scale, context — no
                        emotion, no outfit). Same Shot model for both, so the ② table,
                        YAML plans and the pipeline need no special case.
                        plan_for_type()/plan_subject() are the single selection seam
                        shared by UI + CLI (Style → empty plan). Shot.framing (full /
                        waist-up / close-up / tight-face); coverage() is ②'s
                        requested-coverage panel. Plus apply_wardrobe() outfit
                        injection + apply_prop_exclusion()
  wardrobe.py           Compositional unisex outfit pool for the outfit column
                        (colour x garment; one pool, no gender picker); dress() is the
                        identity policy's default dressing
  plan_io.py            Save/load shot plans as YAML (user-editable prompt libraries)
  dataset_stats.py      Inspect a dataset folder (count/sizes/aspects/① provenance) ->
                        target steps, auto repeats + bucket ladder, so ⑤'s numbers are
                        derived not guessed. provenance() reads ①'s `dd_source` PNG chunk
  trainer_configs.py    Emit LoRA-trainer configs (ai-toolkit config.yaml / kohya
                        sd-scripts kohya-dataset.toml / musubi dataset.toml / Fizgig
                        fizgig-dataset.toml) + run-command builders + model registry +
                        the validation pack (validation/: prompts, validation.md, scores
                        CSV). ModelPreset carries per-arch train/sample knobs
                        (noise_scheduler/sample_guidance/sample_steps/epochs) and
                        expects_tags (drives the caption/model sanity check).
                        validation_prompts() varies by TrainConfig.dataset_type;
                        exposure() is the steps/epoch math; caption_mismatch_warning()
                        is the ④→⑤ advisory
  user_config.py        Persist trainer install paths, last training settings, the header
                        dataset type, and the custom captioner endpoint (URL/model/
                        key-env-NAME/spacing) to .cache/user_settings.json (no secrets;
                        gitignored)
  update_check.py       Best-effort GitHub-release check (cached 24h) -> dismissible
                        UI banner when a newer version is published
  comfy_api.py          Thin ComfyUI HTTP client (upload, queue, poll, fetch, free).
                        _combo_options()/_server_filename() validate configured model
                        filenames against the server's own combo list (separator/case
                        -insensitive match, raises a named-setting+closest-match error
                        on a genuine miss) — see the ComfyUI model-lookup gotcha.
                        server_status() reports WHY the server is unreachable;
                        missing_node_types() preflights the graph's node classes; and
                        describe_rejection() translates ComfyUI's /prompt 400 body
                        (missing_node_type | node_errors | other) into one sentence
  engines/
    base.py             Engine protocol + GenerationError
    gemini.py           Cloud engine (Gemini image models via google-genai) with
                        cached, force-refreshable image- AND caption-model lists
                        (list_image_models / list_caption_models). Retries transient
                        statuses with backoff (GENERATE_RETRIES / GENERATE_BACKOFF_S)
                        and reports failures through friendly_api_error().
                        shot_aspect() sets 2:3 / 1:1 per shot; references are capped
                        at the model's character limit (CHARACTER_REFS)
    comfyui.py          Local engine. LOCAL_MODELS maps the engine key to a template:
                        "comfyui" = Fibo 2.0 Edit Turbo (fibo2_edit, default),
                        "comfyui-qwen21" = Qwen-Image 2.1 (qwen21_edit). Loads the
                        template once (a missing model fails before any shot), then one
                        LoadImage per reference up to LDS_LOCAL_MAX_REFS
  comfy_workflows/*.json  API-format ComfyUI graphs (restore, isolate ×2, qwen21 edit,
                          fibo2 edit)
  comfy_workflows/legacy/ The pre-0.17 Qwen-Image-Edit-2511 + Multiple-Angles graph, kept
                          for anyone who wants it; nothing loads it (see its README)
```

## Testing & CI

`pytest` (config in `pytest.ini`) covers the pure logic — the tagger `select_*`/`format_*` seams,
caption finalization/lint, trainer-config rendering, package/zip resolution, shot planning,
`comfy_api`'s filename-matching/combo-cache seam, the single-device pin, etc. — without
downloading a model or touching the network (heavy backends are lazy-imported and mocked;
`comfy_api`'s tests monkeypatch `httpx.get`). Run the suite with `pytest -q`; lint with
`ruff check .` (rules in `pyproject.toml`: `E`/`F`/`W` flake8 parity plus `I` import order,
`UP` py310+ idiom, `C4` comprehensions and `B` bugbear. `E501` is off — prose comments run
long on purpose — and `B008` is off because `typer.Option(...)` **is** the Typer API for a
default. See *Deferred* for why a type checker is not in that list).

UI wiring gets its own test files (`test_ui_wiring_*.py`, `test_identity_sync.py`) that read
`app.demo`'s real dependency graph rather than the layout source, because Gradio fails
*silently* here: a control left out of a click's inputs simply does nothing, and a handler
wired to the wrong component quietly receives someone else's value.

The suite is **hermetic by fixture**: `tests/conftest.py`'s autouse `_isolate_run_dirs`
repoints `settings.runs_dir` / `output_root` / `shot_plans_dir` at `tmp_path` for every
test. Without it, `cli build`/`generate` called the real `pipeline.new_run_dir()` even
with the stage functions stubbed, so each run of the suite left a fresh `runs/<stamp>/`
in the working copy — 59 stray folders had accumulated, several holding a full 24-shot
set. If you add a test that legitimately needs a real output root, opt out explicitly
rather than deleting the fixture.

`.github/workflows/ci.yml` runs both on every push to `main` and every PR, across Python
3.10-3.13. It installs `requirements.txt` only (**no `torch`**): the suite is CPU-only and never
needs the real ML backends, so CI stays fast and deterministic. The workflow declares
`permissions: contents: read` — it only ever reads the repo, so the default write-capable token
is more authority than it needs.

The setup/launch scripts are the one thing `pytest` cannot reach. They are validated by running
them: `setup.bat` against a stubbed copy that exercises every branch (happy GPU/CPU, fresh venv,
old Python, new Python, pip failure, doctor failure) asserting no cmd parse error and that every
path pauses, plus one real fresh-venv install; `bash -n` and failure-path runs for the `.sh`
pair. The fragile logic was moved into `studio/env_keys.py` precisely so it could be tested
properly — see the shell gotchas.

## Design rules

1. **Every stage is standalone.** Stage functions take explicit input paths and an
   explicit output folder; none of them require state from another stage. The UI's
   "auto-fill the next tab's folder" is convenience wiring in `app.py` only.
2. **Local/cloud is a per-stage choice**, selected at call time (engine key, captioner
   key, isolation/restore backend), never a global mode. **Documented exception:** the
   header **Dataset type** (Character/Style/Concept) *is* global — a dataset is one type,
   and per-tab type controls invite mismatch. It only tunes prompts/defaults; stages
   still run standalone (see the dataset-type gotcha).
3. **Heavy imports are lazy.** `torch`/`transformers`/`google-genai` are imported inside
   the functions that need them, so cloud-only or export-only use never loads them.
4. **Captions are `.txt` sidecars** next to the images. That makes stage ③ composable
   with anything (hand-written captions, other tools) and lets export (④) work on any
   folder that has pairs.

## Maintainer principles (standing demands)

These are the project owner's repeated, non-negotiable expectations for every change. They
sit alongside the architectural Design rules above and apply to all future work — treat a
change that violates one as incomplete.

1. **No bloat, no unwarranted complexity.** Add code, dependencies, UI, and abstractions only
   when they earn their place. Prefer reusing an existing seam over inventing a new one; prefer
   a small pure function over a framework. If a feature can't be justified as *genuinely useful*,
   it does not go in — never add things for the sake of adding them.
2. **Efficiency.** Keep startup fast (heavy imports stay lazy), keep the hot paths cheap, and
   don't do work the user didn't ask for. Advisories are numpy/string-only unless a real model
   is unavoidable.
3. **Help/tooltips stay useful and current.** Every non-obvious control carries a concise `info=`
   tooltip; when behaviour changes, update the tooltip in the same change. Guidance must be
   accurate — a stale hint is worse than none.
4. **Sensible defaults, optimized for modern models.** Defaults target current-model dataset
   building (Flux / Krea 2 / Qwen-Image / SDXL): prose captions by default, 1024 long-side, a
   modern flow-matching trainer preset, cloud engine for no-GPU users. New controls default to
   the safe/no-op choice. Re-audit defaults whenever a stage changes.
5. **README stays human-readable and useful without being long.** Features/why-use-it up top,
   marketable but accurate, scannable. Trim before adding; deep detail lives in this file.
6. **Keep every MD file updated in the same change.** `README.md` and `docs/ARCHITECTURE.md`
   (module map, gotchas, roadmap, version line) must reflect the code as it lands, not later.
7. **Log genuinely-useful future ideas here, never build them unprompted.** While working, watch
   for enhancements that fit the project shape and record them under "Future ideas & enhancements"
   as candidate to-dos — *only if legitimately useful*. Noting is free; building without a green
   light is not.
8. **Best practices throughout.** UI/UX and ease of use, security (localhost-only, no secrets on
   disk, opt-in/outbound-flagged network), coding (typed, tested, `ruff`-clean, honest output —
   never fake capability), and GitHub hygiene (clear commits, no PRs unless asked, releases when
   a version bumps). Every version bump updates `studio.__version__` **and** ships a GitHub
   Release, or the in-app update check never fires.

## Data flow (full pipeline)

```
sources ─① preprocess→ runs/<stamp>-prepped/*_prepped.png
        └─ restore (comfyui models | basic lanczos) → isolate (SAM3) → [tighten crop] → resize
prepped ─② generate→ runs/<stamp>-generated/<shot-id>.png   (one per plan row;
                     Character 24-shot plan | Concept 18-shot plan; Style never generates)
any folder ─③ caption→ *.txt sidecars (trigger-first; framing per dataset type; per-model template)
folders(s) ─④ export→ datasets/<name>-dataset/NN.png + NN.txt + metadata.json (+ dataset_type,
                     caption_style) + metadata.jsonl
dataset ──④ hand-off (opt-in) → <dataset>/.lora-studio/ratings.json (Idiot LoRa Builder schema)
dataset ──⑤ train  → writes ai-toolkit config.yaml OR kohya/musubi dataset.toml into the
                     dataset folder + prints the run command (optional; nothing launched)
```

Dataset types: **Character** (default; identity, 24-shot set in ②), **Style** (an aesthetic —
caption the *content*, not the look; bring your own images, start at ③), **Concept** (an
object/action/idea — caption the *context*, not the fixed form; 18-shot object set in ②).
The type is chosen once in the header, remembered between launches (`user_config`), and tunes
caption framing, the ② shot plan and its character-only controls, the ① isolation default and
SAM3 subject, the ⑤ sample prompt, and the ④ metadata. **Style never generates** — an aesthetic
can't be synthesized from a reference the way an identity or an object can — so ②'s buttons are
disabled for it in the UI and `cli.py build --dataset-type style` skips the stage outright.

## Selection flow (②→③→④)

Curation is the point of ② and ③, so a user's pick is data the app must not lose. Three
pieces, all in `app.py`:

**1. Click-to-pick galleries.** A Gradio `Gallery` is output-only, so each picker is a
`Gallery` + `CheckboxGroup` pair driven by one list of rows — `(image path, checkbox
value, base label)` — held in a `gr.State` (`gen_rows` / `cap_rows` / `exp_rows`). The
gallery caption carries `✅`/`⬜` as its **first** characters so the state stays readable
when a long label truncates.

The **CheckboxGroup is the single source of truth**. A thumbnail click is forwarded to
the box at the same position by `_PICKER_SCRIPT` (a ~30-line vanilla-JS listener injected
via `gr.Blocks(head=)`), which pairs the two by `elem_id` through `PICKER_IDS`. Gradio's
own `Gallery.select` event **cannot** drive a toggle — see the Gotcha. The only Python
edge is:

```
CheckboxGroup.change  --_picker_mark-->  gallery labels
```

`.change` fires for programmatic updates too, so a reload, a quick-select button and a
thumbnail click all re-mark the gallery through one path. The script also flips the
clicked label's mark optimistically, because that round-trip is ~1.5 s and a picker that
slow reads as broken; the server value overwrites it moments later. If the script never
runs, the checkbox list under every gallery still works exactly as it always did.

Galleries are `allow_preview=False` so a click *toggles* rather than opening a lightbox.
Gradio's fullscreen icon is part of that same preview UI, so with preview off there is no
way at all to see an image bigger — hence the per-gallery **🔍 Zoom on click** checkbox
(`_set_zoom`), which flips `allow_preview` back on; the script then leaves selection alone
so opening an image to look at it can't silently change the pick.

**2. A pick is never reset behind the user.** `load_caption_folder(folder, selected=)`
and `_gen_gallery(results, selected=)` take the current pick and keep it; `None` means
"fresh load, select all". `do_caption` passes the user's selection straight back
through, and `do_refresh_disk` keeps rejected shots rejected.

**3. The pick carries forward.** `cap_carry` (a `gr.State` of absolute paths, merged by
`_merge_carry`) records what ③ actually captioned; `_export_preselect` checks exactly
those in ④ when they intersect the listed folders. It **falls back to all** when there
is no overlap, so ④ still works standalone on a folder that never went through ③
(Design rule 1). Both hand-off buttons (`➡ Send kept shots to ③`, `➡ Send captioned
images to ④`) also return `gr.Tabs(selected=...)` via `_goto_tab` — every `gr.Tab` now
carries an `id` for exactly this reason.

## Dataset identity: one name, one trigger (0.16.0)

The name and the trigger word are **single components in the header**, above the tabs
(`project_name` / `project_trigger`, `elem_id` `dd-name-project` / `dd-trigger-project`).
②'s prompt builder, ③'s captioner, ③'s caption lint, ④'s packager and ⑤'s config writer
are all wired directly to those two. `on_dataset_type_change` relabels that one pair
(Character/Style/Concept name) instead of four boxes.

**Why they are not per-tab any more.** Each tab used to own a copy, carried forward by
`_fill_if_empty` — "copy into the next tab *if* that box is still blank". The first
dataset of a session seeded ④ and ⑤ and every later one silently kept the earlier value;
a user exported a whole dataset stamped with a name and trigger from several runs back
and only found out at the end. Nothing in the UI restated what was about to be used.

**Live mirroring was tried first and is worse.** With the copies kept and synced both
ways on `.input` (which, unlike `.change`, fires only for a human edit, so there is no
feedback loop), Gradio dispatches one round trip **per keystroke**; unqueued, the replies
land out of order and the mirrors settle on a *prefix* of what was typed — typing
"Sy Snootles" in the header left the other four boxes reading "Sy ". Queuing them fixes
the ordering but puts every keystroke behind a running generate/caption job. The state
that cannot disagree is the state that isn't duplicated.

Two deliberate exceptions:

- **⑤'s "LoRA name"** stays its own box: it is the trained *file's* name, not the
  subject's, and people legitimately want `-v2`. It is **not** auto-filled (an
  auto-filled box is exactly what went stale) — blank means "follow the header name",
  slugified on the way, because it becomes a filename.
- **The CLI keeps `--name` / `--trigger` per subcommand.** A CLI invocation is explicit
  and stateless; there is no second copy to drift from.

④'s result line ends with the name and trigger it stamped, plus a warning when the
trigger is empty. That receipt is what makes a wrong value visible *before* a training
run, and is the part of the fix that survives whatever the layout does later.

`tests/test_identity_sync.py` reads the live `demo` event graph: exactly one of each box,
every stage wired to it, no name leaking into the trigger group, and `_fill_if_empty`
gone. Layout mistakes here are silent — a handler reading the wrong component just
quietly gets someone else's value.

## Gotchas (hard-won)

- **`Gallery.select` cannot implement a toggle.** It only fires when the clicked index
  *differs* from the one the component already holds, so a second click on the same
  thumbnail is swallowed — an image could be unpicked and never re-picked without first
  clicking some other image. The internal index is **not** resettable from the server
  either: `gr.update(selected_index=None)` is stripped by `utils.delete_none`
  (`blocks.py`, "if update is passed directly (deprecated), remove Nones"), and even the
  `gr.Gallery(selected_index=None)` constructor form — which *does* survive that step —
  doesn't reach the component's internal index, which is only seeded at mount. All three
  were tried against a live app before settling on forwarding the click to the
  CheckboxGroup in the browser. Don't re-litigate this with another `select` handler.
- **A dropdown built with `choices=[]` can only be re-valued with `gr.update()`.** ③'s
  Prev/Next returned `gr.Dropdown(value=names[idx])`. The constructor form merges over the
  component's **original** constructor args — where `choices` was `[]` — so the new value
  failed validation ("not in the list of choices"), warned, and could be dropped, leaving
  the buttons silently doing nothing. `gr.update(value=…)` sets the one prop without
  re-running that validation. Where both change together (`_editor_relabel`) the
  constructor form is correct, because it supplies `choices` in the same update; splitting
  them into two updates briefly left the dropdown holding a value not in its choices.
- **Gradio renders its own selection tick as each option's first child.** ③'s picker marked
  captioned files with a leading `✓`, which made the selected-and-captioned row read
  "✓ ✓ img01.png" (the first tick is Gradio's, `visibility:hidden` on unselected rows).
  The mark trails the filename instead — leading tick = selection, trailing = captioned.
- **`gr.update(x=None)` silently drops the key; `gr.Component(x=None)` doesn't.** The
  two update forms are *not* equivalent for None values — `postprocess_data` runs
  `delete_none(..., skip_value=True)` on a raw update dict, so any `None` except `value`
  vanishes with no error. Conversely `gr.update()` is the right form when you want to
  change **one** prop, since the constructor form merges over the component's previous
  constructor args. Pick deliberately.
- **Every `launch()` argument lives in `app.LAUNCH_KWARGS`.** Gradio 6 takes `head=` (the
  gallery picker script) and `css=` at `launch()`, not on `Blocks`. Keeping them in one dict
  lets `tests/test_launch_security.py` build the real app and check the security settings
  without starting a server.
- **Gradio's bundled SemiBold font is a 55-glyph subset.** `SourceSansPro-SemiBold.woff2`
  (6.30) has "A" and "B" but not the rest of the alphabet, so bold text drew "A" in true
  semibold and every other letter in faux-bold Regular ("own API key" looked like two fonts).
  `_FONT_FIX` in `app.py` maps weight 600 to the complete Bold file Gradio also ships.
- **Gradio 6 starts a Textbox with no `value=` at None** (Gradio 5: `""`). A box the user
  never touched (③'s prefix inside a closed accordion) reached handlers as None and
  `.strip()` raised. `app.py` sets every such Textbox to `""` after the layout is built;
  `tests/test_gradio6_defaults.py` pins it. New Textboxes need nothing extra.
- **The test suite must not write the user's settings.** `tests/conftest.py` repoints
  `user_config.USER_SETTINGS_FILE` at tmp; before 0.21.0 a suite run overwrote the real
  `.cache/user_settings.json` (dataset type, trainer, epochs).
- **A cross-tab hand-off must move the user, not just the data.** "Send kept shots to ③"
  wrote its confirmation into a Markdown box that lives *on the ③ tab* — invisible from
  ②, so the button read as doing nothing at all. Any hand-off needs three things: switch
  the tab (`_goto_tab`), leave a note on the tab you came *from*, and preselect what you
  sent. Silence is indistinguishable from a broken button.
- **Write per-item results as they arrive, not after the loop.** `caption_images`
  collected every caption in memory and the caller wrote sidecars only once it returned,
  so a single Gemini 503 on the last image of a batch discarded 15 captions the user had
  already been billed for. The `on_item` callback exists solely so the sidecar hits disk
  immediately. Any future batch stage over a paid API needs the same shape. Quick build Finish
  and `cli build` (`pipeline.build_finish`) skipped it until 0.22.1 and lost every caption to
  one failure; they now persist per item too and the error names how many were saved.
- **One refused image must not end a caption batch (0.23.0).** Gemini answers some images with
  a `PROHIBITED_CONTENT` block every time. `caption_images` used to raise on it, and since
  "Skip already-captioned" resumes from the same image, the batch could never get past it.
  Each image is now its own try: a failure is logged and skipped, and the batch raises
  `CaptionFailures` at the end with the captioned items attached. Three failures in a row
  (`CAPTION_FAIL_STREAK`) still stop at once with the original error: that is a down service or
  a bad key, not one image. Quick build Finish and `cli build` export around the failures and
  say how many were left out.
- **Captioners state absences no matter what the prompt says.** "Not a drawing", "no visible
  clothing", "she wears nothing": every VLM tried does it, and each named thing becomes a word
  the trigger learns. `captioner.strip_absences` removes those clauses from prose captions after
  the fact (tags pass through untouched). Prompt wording alone did not stop it.
- **Black-and-white and sepia shots need a caption sentence.** A monochrome tile that is not
  captioned as one teaches the trigger "sometimes grey". `quality.tone` tells colour from
  B&W/sepia by the 95th percentile of channel spread, not the mean: the mean flagged a sixth of
  real colour shots that sat on grey backdrops, while p95 kept every one of them above the
  threshold. ③ appends "The image is black and white." (or sepia) to prose captions of
  character and concept sets, unless the caption already says so; style sets are left alone,
  since there the monochrome may be the style.
- **The generated shots' medium was hard-coded, so an illustrated reference came back
  photographic.** A user reported it and it was a real defect, not a missing feature:
  `_build_local_prompt` appended `"photorealistic, consistent identity"` to every non-angle
  shot and `_build_cloud_prompt` opened with `"Generate a photorealistic image of …"` on
  **all** of them. `studio/shot_style.py` replaces both. Three rules make the fix correct:
  (1) **`match` instructs, it does not merely stay silent** — deleting the medium word lets
  the model drift to its own prior, so the clause actively says "keep the reference's
  medium, not a photograph"; (2) **the style is introduced, not appended** (`Rendered as
  …`) — a style written as a trailing noun phrase gets drawn as scene *content* (ask for
  "a View-Master slide" and one appears in the picture); (3) **never "photorealistic" for
  photographic output** — that word names an idealized, CG-adjacent render, so the
  `photographic` preset is built from camera vocabulary (lens, depth of field, sensor,
  texture) instead. A test sweeps every style × both plans × both prompt fields to keep
  the banned wording out.
- **Local and cloud prompts are the same sentence.** Qwen-Image 2.1 follows the plain-English
  instruction Gemini gets (`shotplan._instruction`), and kept identity *and medium* (photo,
  anime, 3D creature) far better with it than 2511 did with terse tags. The one difference:
  close-ups keep their setting locally, because without it every close-up came back on the
  reference's own backdrop. Every kind, angles included, ends with the style sentence.
- **A stage that loops over user files must isolate each item.** ① was the last stage
  without this: `preprocess_sources` let one `IsolationError` (SAM3 finding no subject in
  image 3 of 20) unwind the whole batch, and `app.do_preprocess` turned it into a
  `gr.Error` — which discards the outputs, so every image already preprocessed was thrown
  away and ②/③ were never auto-filled. The failure is now *data*: `failed_report()` puts it
  in the returned list with `output=None`, the batch continues, and the UI shows the
  successes plus a named, actionable reason per skipped image. Any future batch stage over
  user-supplied files needs the same shape.
- **Even a total failure should return, not raise.** The all-fail path was written as
  `gr.Error` first — "nothing was produced" felt like the textbook case for it. Driving it
  in a browser proved otherwise: `gr.Error` paints an "Error" pill over *every* output
  component **including the Log**, which is exactly where the per-image reasons live, so the
  app reads as broken rather than as having been given bad input. ① now returns normally
  with a ❌ note + `gr.Warning`, keeps the Log, skips the ②/③ auto-fill (pointing them at an
  empty folder is worse than leaving them alone), and `rmdir`s the empty run folder.
  `gr.Error` is left for "you gave me no input at all" and an unwritable output path.
- **A stage that writes its output in more than one step must be atomic.** Restoration
  writes `out_path` *before* isolation runs, so an isolation failure used to leave a
  restored-but-not-isolated, **not-resized** image behind (measured: 1024x1280 in a
  1024-target run). `list_images` then served it to ②/③ as a finished source — ③ reported
  "3 images loaded" when only 2 had succeeded. Silent contamination of the dataset, and a
  strong candidate for the user report that the app "stopped working" after an isolation
  error: the run folder *looked* populated. `preprocess()` now wraps the whole stage and
  unlinks `out_path` on any exception.
- **An error message must name the file the USER knows.** The isolation failure named
  `cat_prepped.png` — the restored intermediate, which the atomic cleanup then deletes — so
  the user was sent looking for a file that does not exist. `isolate_subject(label=)`
  carries the original source name for messages.
- **Toasts are plain text; notes are markdown.** `gr.Warning`/`gr.Error` popups do not
  render markdown, so `**Subject to keep**` and backticked `` `person` `` appeared with
  their literal syntax in the popup. `app._plain()` strips both for toast copy; the
  Markdown note keeps the emphasis.
- **`gr.Error` discards the outputs; `gr.Warning` doesn't.** Raising `gr.Error` from an
  event handler aborts it, so partial work can't be reported *and* the UI can't be
  refreshed. The partial-failure path calls `gr.Warning(...)` (a toast) and returns
  normally, so the finished captions, the unchanged selection and the resume instructions
  all survive. Reserve `gr.Error` for "nothing happened at all".
- **Stop is cooperative, between items, and is not a failure.** `studio/jobs.py` holds a
  `threading.Event` (Gradio serves the Stop click on a different thread from the stage it
  interrupts); the three batch loops check it *before* starting each item, so the one in
  flight completes and the rest are simply never started. Two consequences worth keeping:
  a stopped run returns partial results **normally** (never an exception), and shots that
  were never attempted are left out of the results entirely rather than recorded as
  failures — which is what makes "Generate/regenerate UNCHECKED shots" the resume path.
  Every stage MUST call `JOB.start()` before its loop, or a stop left over from the
  previous run cancels the next one instantly.
- **A regenerated shot retires its sidecars (0.24.1).** `_retire_sidecars` renames the replaced
  image's caption and `face-` crop to `.old`: "Skip captioned" kept the old caption and Export
  shipped it with the new image. Renamed, not deleted, because the caption may be hand-written.
- **The Stop button must be wired `queue=False`.** With Gradio's default queued dispatch
  the click waits its turn *behind the very job it is meant to interrupt*, so it only runs
  once that job has finished on its own — i.e. it does nothing, slowly.
- **"Regenerate unchecked" derives its redo set from the PLAN, not from the results.**
  It used to compute `{r.shot.id for r in results} - kept`, so a shot that never ran (the
  run was stopped, or the engine failed before reaching it) was invisible to it and could
  never be produced without regenerating everything. Reading the plan makes the same button
  the resume path after ⏹ Stop.
- **ComfyUI reports a broken graph in three different shapes, all as a 400 from /prompt.**
  Captured from a live ComfyUI v0.29 rather than guessed: `error.type ==
  "missing_node_type"` carries `extra_info.class_type`; `prompt_outputs_failed_validation`
  carries `node_errors{id: {class_type, errors[{details, extra_info.input_name}]}}`;
  everything else (`prompt_no_outputs`, `invalid_prompt`, …) only has `error.message`.
  `describe_rejection()` handles all three plus a non-JSON body (a proxy's HTML error
  page). The old code printed `r.text[:500]` — raw truncated JSON. Since the bundled
  workflows are **core-nodes-only by policy**, an unknown node almost always means an
  out-of-date ComfyUI, and the message says so; `missing_node_types()` preflights the graph
  against `/object_info` so that failure arrives before the image upload, not after.
- **"Not reachable" is not a diagnosis.** `server_status()` distinguishes connection
  refused (nothing listening → start it, or fix `LDS_COMFY_URL`), a timeout (starting up or
  busy loading a model), and a non-200 answer (something *else* holds that port), and names
  the URL it tried. `is_up()` is now a thin wrapper over it, so `doctor` and the engine
  share one implementation.
- **Retry only what a retry can fix.** `is_transient_api_error` gates on status: 429/5xx
  are retried with backoff, 4xx client errors are not. Retrying a bad key or a rejected
  request just makes the user wait for the same failure — and on a billed API, pay for it
  more than once. An immediate retry with no delay (what `GeminiEngine` used to do) is
  also useless against a 503, which *is* a demand spike.
- **`google-genai` warns about env keys we never use.** With both `GOOGLE_API_KEY` and
  `GEMINI_API_KEY` set, the SDK logs "Both … are set. Using GOOGLE_API_KEY." on every
  client construction. We always pass `api_key=` explicitly, so **neither** env var is
  consulted — the line is not just noise, it tells the user the wrong key is in play.
  `config.gemini_client()` is the single client factory and filters that one record;
  construct clients through it, never `genai.Client(...)` directly.
- **"Skipped" has to say what the denominator was.** ④'s result listed skipped-for-no-
  caption images with no context, and a user who had unchecked 8 of 24 read it as a
  complete skip list and asked why only one was named. Unchecked images are never
  candidates, so they are never mentioned; the message now states "N of the M image(s)
  you checked" everywhere so the two kinds of exclusion can't be confused.

- **Never put an unescaped `(` or `)` inside a cmd `if … ( … )` block.** cmd ends the block
  at the first bare `)`, so `echo free-tier captioning (SFW, rate-limited)` inside an `if`
  left a stray `.` behind and the script died with `. was unexpected at this time`. This
  shipped in `setup.bat` 0.11.0: it killed setup immediately after the Gemini key prompt,
  so users got a Gemini key written, no Groq/HF prompt, no "Setup complete" — and, because
  nothing paused, an instantly-closing window with no message. `setup.bat` now uses
  `if not X goto :label` instead of parenthesized blocks, and every failure path goes
  through `:die`, which pauses. **A `.bat` must never exit without pausing** — double-clicked,
  `exit /b 1` closes the window before anyone can read the error.
- **Batch/bash are the wrong place for `.env` editing.** The two setup scripts each
  hand-rolled it and each broke differently: `setup.bat` *skipped* a key already present
  (so a typo'd key was unfixable through the installer) and `echo K=v>> .env` glued onto the
  last line of a file with no trailing newline; `setup.sh` appended unconditionally, so every
  re-run duplicated all three keys. Both echoed the key in the clear. It now lives in
  `studio/env_keys.py` behind `cli.py keys`, is unit-tested, prompts via `getpass`, and
  behaves identically on both platforms. The shells only run pip.
- **`.bat` files must be CRLF, `.sh` files LF** — enforced by `.gitattributes`
  (`*.bat text eol=crlf`). An LF-only batch file breaks `goto`/`:label` resolution in cmd,
  which `setup.bat` depends on throughout. A fresh clone gets this right; a working tree
  whose files were written by LF-emitting tools does not, so test from a real clone.
- **`LDS_`-prefixed keys outrank the bare names.** `Settings` uses `env_prefix="LDS_"`, so
  pydantic-settings fills `gemini_api_key` from `LDS_GEMINI_API_KEY` in preference to
  `GEMINI_API_KEY`. Anything that reports or writes a key must handle both spellings:
  reporting only the bare name called a working key "not set", and *writing* only the bare
  name would leave a stale `LDS_` line still winning at runtime, so the user's "changed" key
  would silently have no effect. `env_keys.set_managed_key` lands on whichever spelling the
  file already uses. `HF_TOKEN` needed a `Settings.hf_token` field added for the same
  reason — without it `LDS_HF_TOKEN` was read by nothing at all.
- **Export copies source bytes verbatim, so the extension must be the source's.** It used to
  hard-code `NN.png`, which wrote JPEG bytes into a `.png` and declared `.png` in
  `metadata.jsonl` — a real mislabel, since stage ④ is documented as working on *any*
  folder. `package.py` now preserves the (normalised, lowercased, `.jpeg`→`.jpg`) suffix and
  `metadata.jsonl`'s `file_name` is the name actually written, which HF `imagefolder`
  resolves literally. Captions still pair by stem, so a mixed-format folder is fine.
  The exceptions are BMP and TIFF, which are re-encoded to `NN.png`: ai-toolkit's loader
  reads only jpg/jpeg/png/webp and silently skips the rest, leaving an orphan caption.
  `.jfif` (Chrome's name for a downloaded JPEG on Windows) is listed and exports as `.jpg`.
- **Caption sidecars are user files; read them forgivingly.** Every read used strict
  `encoding="utf-8"`, so a cp1252 `.txt` from another tool raised `UnicodeDecodeError` and
  killed the whole stage, and a UTF-8 BOM silently prefixed `﻿` to the trigger word in
  every caption. `config.read_caption()` (`utf-8-sig`, `errors="replace"`) is now the single
  reader for all of them.
- **`create_repo(exist_ok=True)` does not change visibility.** Publishing "privately" into a
  repo that already exists and is public left it public while the UI said private.
  `hf_publish` now checks and warns plainly rather than implying a privacy guarantee.
- **`facebook/sam3` is gated.** Users must accept Meta's license on the model page and
  authenticate (`HF_TOKEN` in `.env` or `hf auth login`) or `isolate.py` raises a clear
  error with instructions.
- **Rear views hallucinate** when generated straight from a front reference. The shot
  plan chains them (`chain_from`) off a generated side view; chained shots always run
  last, and the chained image is passed *first* so single-reference engines rotate
  stepwise.
- **SAM3 usually does NOT merge props into the subject segment** — and the exclusion
  step must not assume it does. Measured on a reference image (character with a backpack
  and a belt radio): only **3% of prop pixels** fell inside the `character` mask. Because
  `isolate_builtin` composites with `np.where(subject, image, white)`, everything outside
  the subject mask is *already* white, so a prop SAM3 excluded is gone whether or not it
  is subtracted. Subtracting it can therefore only remove genuine subject pixels.
  `isolate_builtin` measures the subject/prop overlap and, below
  `_MERGED_PROP_OVERLAP`, reports the exclusion as a no-op instead of carving. The
  feature still earns its place for genuinely merged props (a microphone gripped in a
  hand), which is the case it was built for.
- **Never dilate the exclusion mask by default.** Growing it cannot remove out-of-subject
  halos (they are already white) — it can only eat the subject. At the old
  `max(2, long_side // 200)` (7px on a 1480px image) it destroyed **2.75% of the
  character**, versus 0.39% for a raw subtract and 0% for no exclusion at all.
  `LDS_EXCLUDE_DILATE_PX` defaults to 0 and exists only for the merged-prop case.
- **Tighten-crop reads the composite, not the mask.** `crop_to_content` crops the isolated
  image to the bounding box of its non-white pixels — both isolation backends composite onto
  white, so this is backend-agnostic and needs no mask handle. It runs only when isolation is
  on and the toggle is set (default off → the Character path is byte-identical), before the
  resize. An effectively all-white image (nothing found) is returned unchanged.
- **Restoration is judged at the size the dataset holds (0.17.3).** Every JPEG used to be flagged
  "lossy" and sent through DeJPG + the 4x upscale at full size: a 3000x4000 phone photo became a
  12000x16000 PNG, fetched only to be shrunk to 1024. Now "lossy" applies only below 2x the
  target, sharpness is measured after resizing to the target, the upload is pre-shrunk to 2x the
  target, and `_restore_comfyui(upscale=False)` rewires the template's SaveImage to the DeJPG
  output when the source already reaches the target.
- **EXIF orientation is applied at ①.** Phone portraits are stored landscape plus a rotate tag;
  `Image.open().convert()` ignores it, so they entered the dataset sideways. `preprocess()`
  transposes first and hands restore/isolation an upright temp copy (`_stage_copy`) whenever
  the file on disk is rotated or larger than 2x the target.
- **Preprocess output names must not clobber.** `list_images` admits several extensions, so
  two sources sharing a stem (`cat.jpg` + `cat.png`, in one folder or across merged input
  folders) both map to `cat_prepped.png`. `preprocess()` makes the output non-clobbering
  (`_prepped`, `_prepped_2`, …) so the second source never silently overwrites the first —
  same "never clobber" rule `package.py`/`zip_dataset` already follow.
- **SAM3 scores a text prompt as ONE concept.** `"backpack, walkie talkie"` asks for a
  single object that is both, and found *less* than `"backpack"` alone (40,942 px vs
  42,712 px); segmenting each term and unioning found 60,084 px (1.47x). `split_terms()`
  splits on commas and `_segment_terms()` unions per-term masks. The ComfyUI graph has one
  text encoder, so it joins terms with `" or "` as the closest equivalent.
- **Occlusion holes cannot be masked away.** Where a prop physically covers the body, the
  subject mask has a real hole and the composite renders it white. Only inpainting fixes
  that; no amount of threshold/dilation tuning will.
- **Qwen-Image 2.1 draws what a prompt names, even negated.** "Do not include any backpacks…"
  put a backpack on the character in 2 of 8 creature shots (and cost one its tail), so the local
  prompt never carries a negation — `apply_prop_exclusion` edits the cloud prompt only, and a
  test bans "without"/"do not"/"backpack" from every local prompt. Isolate the source in ① to
  keep a prop out locally. (One reference set, one seed — a measurement, not a law.)
- **Three-quarter fronts need camera-orbit wording.** "front-right quarter view" came back as a
  plain front view; "with the camera moved 45 degrees around the character to its right, so the
  character is seen in a three-quarter view showing one side of the face and body" rotates it.
  "turned 45 degrees toward the right side of the image" overshoots to a full profile. The
  *left* shot cannot just say "to its left" — that came back facing image-right too (found in the
  first full live run); "in a three-quarter view, with the character's body and face turned toward
  the left edge of the image" faces image-left. Side, back, low and high views work as plain
  descriptions. The back three-quarter rows (and the concept plan's wording) are the least-tested
  phrases — check them first if a set looks off.
- **Qwen-Image 2.1 numbers (RTX 5090, 0.17.0 A/B).** ~26 s per shot at ~2.4 MP / 25 steps / CFG 1,
  against ~65 s for 2511 at ~1 MP / 40 steps / CFG 4, and ~7 GB of weights against ~20 GB. The
  graph is core nodes only (`TextEncodeQwenImage21`, whose `latent` output sizes the render from
  the reference's aspect ratio). Hard side-light once darkened light hair; soften the setting
  phrase if a set shows it. The model is under the Qwen Research License (non-commercial);
  what users do with their outputs is theirs to decide, the README just names the license.
- **Fibo 2.0 Edit Turbo is the default local model (0.22.0).** Local A/B on 2026-11-24 (RTX
  5090, 3 stock subjects, deviser's own photographic shot prompts, seed 1), likeness = ArcFace
  cosine of the generated face to the reference face (the same photo flipped scores 0.93-0.96,
  different people under 0.09):

  | Model / setting | Likeness | Angle and scene following | Look |
  |---|---|---|---|
  | Qwen-Image 2.1 | 0.739 | Weak: often keeps the reference pose and background | Photo |
  | **Fibo 2.0 Edit Turbo, 4 MP** | **0.80** | Strong: real 3/4, profile, back, seated full body | Photographic, detailed skin |
  | Fibo 2.0 Edit Turbo, 1 MP | 0.785 | 3/4 heads on "full profile" | Soft faces |
  | Fibo 2.0 Dev, 24 steps CFG 5 | 0.81 | Turns the face to camera on back views | Softer; ~4x slower |
  | MiniMax H3-Image | 0.57-0.63 | Strong | Filmic, identity drifts |
  | SenseNova U1.6 | 0.40 / 0.22 | Strong | Cartoonish: rejected |

  A later check (2026-12-15, SFace cosine, one subject, six shots) tried H3 for the scene with
  a Fibo 2.0 FaceDetailer identity pass on top (a user workflow that needs Impact Pack and
  Ultralytics). It scored 0.44-0.64 against Fibo alone's 0.62-0.92 on every shot, copied the
  reference outfit and missed the low angle, at about 53 s a shot. Fibo alone stays.

  Samplers (euler 6/8, euler_ancestral, er_sde, res_2s, beta, bong_tangent) all scored
  0.77-0.80; euler/simple 8 stays because it is core. Citation tokens (`<image_1>`) changed
  nothing, so the shared plain-English prompts work as they are. `fibo2_edit.json` sizes the
  output from the first reference's aspect at `LDS_FIBO2_MEGAPIXELS` (GetImageSize + two
  ComfyMathExpression nodes, multiples of 16) and feeds `ScaleROPE` sqrt(1 / MP): without it
  Fibo repeats people above ~1 MP. The engine caps megapixels at 4 (higher untested) and picks
  INT8 "comfy kitchen attention" when ComfyUI's `/system_stats` reports a CUDA device (it is
  Nvidia/AMD only), else "pytorch attention". The A/B covered photographic subjects only. A
  later ten-shot run (2026-12-15) on an anime cel-shaded character with the default `match`
  style kept the medium, the identity and the outfit variety; one seated shot drew a stray shoe
  and the back view looked over the shoulder. Painted and 3D mediums are still untested. **License: CC BY-NC 4.0 (BRIA
  AI)**, the same non-commercial footing as Qwen's. Qwen-Image 2.1 stays as engine
  `comfyui-qwen21`. Open items from the A/B:
  - *Face close-up as a second reference*: a square head crop (about 5x the eye distance)
    as `images.image_2` raised likeness 0.813 to 0.849 over the 15 face-visible shots and
    completed seated full-body shots, but pulled full profiles to near 3/4 and turned one back
    view to camera. Worth it for front, 3/4, low/high, seated and emotion shots, not for
    profiles or back views. Needs a face detector step deviser does not have.
  - *Per-shot aspect*: output follows the first reference, so full-body shots from a landscape
    photo come out small. TextEncodeFibo2 center-crops a single reference to the output size,
    which could cut the body out; test before adopting.
  - *Low angle* follows the night scene but reads as eye level; a stronger phrase is untested.
- **VRAM choreography:** before loading a ~17 GB local captioner, the pipeline asks
  ComfyUI to `/free` its models (best effort) and unloads the in-process SAM3.
- **ComfyUI queue guard:** if ComfyUI already has >10 pending jobs, the client fails
  fast instead of silently queueing behind them — unless `front=True`, which asks
  ComfyUI to put the job at the head of the pending queue (`/prompt` accepts `front`
  and negates the job's priority number). `front` does **not** interrupt the job already
  running, so the UI must not promise "immediate". Polling is always by our own
  `prompt_id`, so another client's jobs are never mistaken for ours. Every stage that
  queues ComfyUI work carries the flag: ① and ② each have a "Prioritize" checkbox, and
  `preprocess`/`generate`/`build` take `--front`. Until 0.17.3 ① had none, so a busy
  queue refused every ComfyUI restore/isolation with advice that only worked on ②. A job's
  timeout restarts while it is still pending (checked every 10 s, for up to `QUEUE_WAIT_S`, an
  hour): a front job waits out whatever is running, and before 0.20.0 a restore queued behind
  a long user job timed out before it started.
- **The bundled workflows use ONLY core nodes.** `isolate_*.json` previously needed
  `MaskPreview+` from the third-party `ComfyUI_essentials` pack — used purely as a hack to
  render a white backdrop — which silently broke the workflows for anyone who didn't
  happen to have that pack. Replaced with core `EmptyImage` + `GetImageSize`.
  `EmptyImage` **must** be sized from the source via `GetImageSize`: hardcoding 1024²
  breaks `ImageCompositeMasked` (`resize_source: false` requires matching dimensions).
  `SAM3_Detect` *is* core (`comfy_extras/nodes_sam3.py`). Keep it this way — a
  third-party node in a bundled workflow is a silent portability failure.
- **Gemini refusals return no image part** — that's detected and reported as a refusal;
  retries don't help, so only transient errors are retried.
- **The Concept plan reuses the character machinery, not a parallel one.** `concept_plan()` emits
  the same `Shot` model with `emotion`/`outfit` left empty, so the ② dataframe, `plan_io` YAML
  round-trip, `apply_wardrobe` (a no-op on an empty outfit) and `generate_shots` need no branch.
  Its angle shots use the same plain-English phrases as the character plan (the three-quarter
  fronts with camera-orbit wording, see above) plus `high-angle`. The non-angle kinds are
  `framing` (scale: detail → wide) and `context` (where it sits / how it's used, including a hand
  for scale).
- **Character-only ② controls are hidden, not just ignored, for Concept.** Wardrobe
  (`OUTFIT_SHOT_KINDS` includes `angle`, so the randomizer *would* dress an object's turnaround)
  and prop exclusion (its clause literally says "show only the character and the clothing worn on
  their body") are character ideas. The UI hides the outfit buttons + blurb and defaults
  prop-exclusion off; the CLI's `_dress()` is a no-op with a note for non-character types and
  `--exclude-props/--keep-props` defaults **per type** (a tri-state `None` option, since a typer
  default can't depend on another flag). `--isolate/--no-isolate` is tri-state for the same reason.
- **Local prompts interpolate the subject — nothing downstream formats them.** `_build_local_prompt`
  used to emit a literal `{subject}` for pose/emotion shots; no caller ever called `.format()` on
  it, so ComfyUI received the braces verbatim in 15 of the 24 character shots. It now takes the
  subject, and `_subject_phrase()` strips a leading article so "the same the object" can't happen
  (the cloud builder had that wart too). Settings are complete phrases ("in a warmly lit interior
  room", "outdoors at golden hour"), so neither builder prefixes its own "in" — that produced
  "in in a warmly lit interior room" / "in against a plain … background".
- **Shot plan is a curated list, not a cartesian product.** Each of the 24 default
  shots combines a unique angle/pose/emotion/setting. Scene/lighting is folded into
  other shot kinds so the dataset is not skewed by many images of the same standing
  pose with different backgrounds.
- **Gemini model lists are cached locally.** `studio/engines/gemini.py` persists the
  live image-model list to `.cache/gemini_image_models.json` and the caption-model list
  to `.cache/gemini_caption_models.json`, both with a 24-hour TTL. The UI seeds each
  dropdown from cache (never a network call on startup); a refresh button force-pulls.
  Both fall back to a static list if the API is unreachable or no key is set.
- **Gemini image models have no `-latest` alias, so the default is `auto` (0.17.3).** The old
  default `gemini-3-pro-image-preview` and `gemini-3.1-flash-image-preview` were shut down on
  2026-06-25, so every fresh install 404'd on its first ② shot. `resolve_image_model()` walks
  `IMAGE_MODEL_PREFERENCE` against the cached live list (never a network call), maps a pinned
  retired preview id to its GA id, and the cost line names what Auto resolved to. A model 404
  now says to refresh and pick another. The live
  list filter must match `nano-banana` ids too — `gemini-nano-banana-2.1` has no "image" in it.
  `models.list` still returns the shut-down `-preview` ids, so their presence proves nothing.
- **Auto prefers Nano Banana 2.1 over Pro (0.17.3 A/B).** One real person, two poor phone
  photos (a cropped, occluded 12 MP shot and a 580 px heavy-JPEG one), both isolated onto white
  by ①, the 24-shot character plan on each model with identical prompts:
  - **2.1** (~$0.82, ~6 min): 24/24, every shot a consistent photograph in a real setting; one
    near-duplicate pair of profiles and one very dark shot.
  - **Pro** (~$3.22, ~7 min): 24/24, comparable likeness, more outfit variety drawn from both
    references, but six close-ups/poses came back on the reference's white background with
    cut-out edges and one drifted to a painted look.
  Neither showed the removed props or the face shadow. One subject and one run each, so treat
  the order as a default to revisit, not a law; the white-background leak should shrink once
  ② references keep their background (0.19).
- **Every image sent to an API goes through `config.api_image()`.** Cloud generation, Gemini and
  OpenAI-compatible captioning used to send raw file bytes labelled `image/png` whatever they
  were, with no size cap. `api_image` passes PNG/JPEG/WebP within the limit through as they are,
  otherwise downscales and encodes PNG (alpha) or JPEG q95, and returns the true mime. Since
  0.24.1 no metadata goes along: PNG text chunks are cut out losslessly (`strip_png_text`), and a
  file with EXIF, XMP or a comment is re-encoded upright with its colour profile kept. A small
  phone photo used to be sent with its GPS location, and sideways. Limits:
  2048 for generation references, 1536 for cloud captions; local VLMs get 1024 (the training size).
- **Update check is best-effort by design.** `update_check.py` hits the GitHub releases
  API on `demo.load` (not at process start, so it can't slow down launch), caches the
  result 24h in `.cache/update_check.json`, and falls back to a stale cache on a failed
  refetch. Any exception is caught and simply shows no banner; it must never raise into
  the UI. `LDS_UPDATE_CHECK_ENABLED=false` skips the network call entirely.
- **The update check reads GitHub Releases, not commits or tags.** It compares
  `studio.__version__` against `GET /repos/.../releases/latest`, which 404s (silently, no
  banner) until a Release object exists — a `git tag` alone is not enough. So **every
  version bump needs both**: (1) update `__version__` in `studio/__init__.py` to match
  the `Version:` line at the top of this file, and (2) publish a Release
  (`gh release create vX.Y.Z --generate-notes`, or the GitHub API) targeting the commit
  that lands the bump. Skipping step 2 means users on the old version never see a notice.
- **User strings in the ai-toolkit config go through PyYAML, never a raw quoted template.**
  The generated `config.yaml` embeds a user-supplied `name`, `model.name_or_path` (which may be
  a Windows checkpoint path like `C:\models\x.safetensors`), and the sample prompt (which carries
  the trigger/name). Splicing those into a hand-written double-quoted YAML scalar breaks the file
  — a backslash is an escape char there and a stray `"` closes the string early. `_yaml_str()`
  emits each through `yaml.safe_dump` (whitespace collapsed to one line first) so quoting is
  always correct. The `.toml` renderers are unaffected: they emit only `.as_posix()` paths and
  numbers, no free text.
- **`python-dotenv` is a declared direct dependency.** `studio/config.py` imports
  `dotenv.load_dotenv` and `Settings` sets `env_file=.env`; both need `python-dotenv` at runtime.
  It is **not** a hard dependency of `pydantic-settings>=2.2`, so it is listed explicitly in
  `requirements.txt` — a fresh install without it fails at import of `studio.config`, which every
  entry point pulls in.
- **Gemini caption default is a rolling alias.** The Gemini captioner defaults to
  `gemini-flash-latest` so it doesn't 404 when a pinned version is decommissioned. The
  Caption tab can refresh and pick a specific model; `Captioner(model_override=...)`
  applies it only when the backend is Gemini.
- **Groq Qwen3.8 is a reasoning model.** Its spec sets `extra_params={"reasoning_effort":
  "none"}` to switch off the `<think>` scratchpad (otherwise the token budget is spent
  on reasoning and the caption comes back empty/truncated), and `_clean()` strips any
  residual `<think>` text, closed or not; a reply with nothing left fails that image. 429s and
  5xx are retried with backoff. Groq meters tokens per minute
  (8K on the base tier) and a captioned image costs ~2.6K, so `min_interval_s` is 20 s and
  `max_tokens` stays ~400. The key is `groq-qwen`; the pre-0.17.3 `groq-qwen3.6` (model shut
  down 2026-09-14) stays as an alias so a saved `.env` keeps working.
- **Custom OpenAI-compatible captioner.** The `custom` captioner carries no endpoint in
  config; either the Caption tab or `cli.py custom-endpoint` (0.12.2 — previously UI-only,
  a CLI-only user had no way to set this at all) collects base URL / model / key-env-NAME /
  request spacing and persists them (minus the secret) via `user_config.set_custom_captioner`.
  At caption time `resolve_captioner_config` (shared by UI and CLI) loads them into
  `spec_overrides`, applied with `CaptionerSpec.model_copy(update=...)` so the registry spec
  is never mutated. The API key is read from the named env var. `cli.py custom-endpoint`
  with no options shows the saved config; passing only some fields keeps the others at
  their last-saved value rather than requiring the whole config restated every time.
- **Caption style is prose / Danbooru tags / e621 tags, per call — not a global mode.**
  `CaptionerSpec` carries three templates (`prompt_template` prose, `tags_template`
  Danbooru, `e621_template` furry/anthro) and `prompt_for(style)` selects one; every backend
  just sends the chosen instruction. Tags exist because Danbooru-trained (SDXL / Illustrious /
  NoobAI) and e621-trained (Pony / furry) checkpoints learn poorly from prose — and Danbooru
  vs e621 are **different controlled vocabularies**, hence two separate tag templates. Both tag
  styles share `finalize_caption(style in {"tags","e621"})`, which lowercases, dedupes,
  comma-joins, keeps the trigger first, and does **not** inject the character name (identity is
  the trigger). An unknown style value falls back to prose rather than raising. Caveat: the
  backend *instructs* a general VLM to emit tags, so output approximates the vocabulary; a
  dedicated tagger is needed for a canonical set. Since 0.22.0 the prose prompt also forbids
  stating absences ("no glasses", "not a photo"): a trigger trained on a caption that names a
  thing learns that thing, negated or not.
- **Dataset type composes prompts; it never stores per-type templates.** Character returns the
  tuned per-model templates verbatim (byte-identical — the default must not regress). Style and
  Concept instead COMPOSE `prompt_for(style, dataset_type, sparse)` from one *framing* clause
  per type (Style → describe the content, not the look; Concept → describe the context, not the
  fixed form; sparse Style → trigger + a few words) plus the same prose/tags/e621 *format*
  directive. That is one framing × one directive, not nine new templates per captioner — the
  anti-bloat choice. JoyCaption keeps its `refer to them as "{subject}"` convention via the
  existing `prompt_style == "llava"` flag; an NSFW spec (detected by the shared `_NSFW_PLAINNESS`
  clause in its template, not by a new field) keeps a plainness directive. `finalize_caption(...,
  dataset_type=)` makes Style/Concept prose trigger-first with **no** alias→name replacement (no
  "the woman"→name mapping for a look or object); tag/e621 finalization is already identity-free
  so it is unchanged. Taggers (`wd_tagger`) ignore dataset type entirely — they read tags from
  image features, not from a framed instruction. This is the one place the global-mode exception
  to Design-rule #2 lives.
- **One handler owns every type-dependent control, and it runs on load too.**
  `on_dataset_type_change` returns updates for all 17 type-sensitive controls across ①–④ (isolation
  default + SAM3 subject, ② guidance/labels/plan/buttons/wardrobe/props, ③ name+trigger tooltips and
  the Style-only sparse toggle, ④ name label) and persists the choice. It is wired to both
  `dataset_type.change` **and** `demo.load`, because the header seeds its value from
  `user_config.get_dataset_type()` — without the load pass a remembered Style/Concept type would
  arrive with Character defaults still applied. A test asserts the handler's return arity equals the
  wired outputs list; Gradio would otherwise mismatch them silently. Style's ② table is
  **empty**, not a character plan — 24 shots you can't generate is a lie the guidance note
  would have to talk you out of.
- **⑤ reconciles the dataset's recorded type with the header.** The header is a remembered global,
  but ⑤ can be pointed at any folder, and the type drives the sample prompt. `dataset_type_note()`
  reads `metadata.json` on Inspect and reports the recorded `dataset_type`/`caption_style`, warning
  when it differs from the header. Advisory only, silent for datasets without metadata, and never
  raises on a corrupt file.
- **The tagger is a captioner backend, not a style.** `backend="wd_tagger"` runs an ONNX
  tagger that emits canonical tags directly from image features — so it *ignores* the
  prose/tags/e621 selector and the dataset-type framing, and both `caption_images` and the UI's
  test path force `style="tags"` for it. Its pure selection/formatting logic lives in `tagger.py`
  free of model/file I/O and is unit-tested; `onnxruntime` and the huggingface download are lazy.
  Preprocessing is exact and non-obvious (white-pad to square, resize, **RGB→BGR**, float32
  **0–255, no normalization**, NHWC) — do not "tidy" it. Outputs are already sigmoid probabilities.
- **Danbooru and e621 taggers share one code path; only the tag file + categories differ.**
  WD (`selected_tags.csv`) and Z3D-E621 (`tags-selected.csv`) both expose `name`/`category`
  columns. The *meaning* of the category ids differs, captured in `SCHEMES`: Danbooru
  {general:0, character:4}; e621 {general:0+5(species), character:1(artist)/3(copyright)/4/
  8(lore)} with meta/invalid dropped. e621 **species** rides the general threshold; artist/
  character/copyright ride the higher character threshold. The e621 model
  (`toynya/Z3D-E621-Convnext`) is a community weight — its output should be spot-checked.
- **Tagger thresholds flow through `spec_overrides`, not a new arg.** The ③ sliders set
  `general_threshold`/`character_threshold` via `CaptionerSpec.model_copy(update=…)`. The rating
  and keep-underscores toggles ride the same seam (`include_rating`, `keep_underscores`).
  `merge_tagger_overrides()` is the single place UI *and* CLI fold those four controls in, and it
  is a no-op for any non-tagger captioner.
- **Rating tags are opt-in and Danbooru-only.** WD taggers expose a rating category (cat 9);
  `include_rating` appends only the single highest-confidence one. The e621/Z3D scheme carries
  **no** rating category, so `SCHEMES["e621"]["rating"]` is empty and the toggle is a documented
  no-op for Z3D.
- **The tag drop-list runs before affixes, never on prose, never on the trigger.**
  `drop_blacklisted_tags` filters a comma tag list against a normalized blacklist (lowercase,
  underscores→spaces). It is applied after `finalize_caption` but before `apply_affixes`, so a
  fixed prefix/suffix survives the drop; it is a strict no-op for prose or an empty list; and the
  first token (the identity trigger) is always kept. `parse_blacklist` is the shared normalizer.
- **Caption prefix/suffix is a post-finalize wrap, applied once.** `apply_affixes` runs after
  `finalize_caption` and joins with a comma for tag styles, a space for prose. It exists for
  constant tags the model shouldn't be asked to invent — Pony `score_9, …`, Danbooru
  `masterpiece, best quality`. Empty prefix/suffix is a strict no-op.
- **Advisories are honest heuristics, never a rewrite or a block.** `quality.composition_flags`
  labels exposure/contrast outliers (dark/bright/low-contrast) from luminance mean/std — it does
  **not** claim semantic framing (face/bust/body/back), which would need a detector. `caption_
  lint.py` flags empty / too-short / trigger-missing (anywhere in the caption, since a fixed
  prefix goes ahead of the trigger) / byte-identical captions and, for tag
  datasets only, near-ubiquitous tags. `dedupe.find_near_duplicate_groups` groups images within a
  Hamming distance (default 5, a ④ slider). All never edit or block; all call sites wrap them in
  try/except so an unreadable folder degrades to no report. Two lint choices keep it trustworthy:
  `min_words` defaults to 2 (only near-junk is "short"), and the tag reports are gated on
  `looks_like_tags()` (avg ≤3 words/segment) so prose never produces a meaningless frequency list.
  Note a dHash quirk: flat/solid images all hash alike, so near-blank frames may group — acceptable
  for an advisory.
- **The CLIP 77-token warning is exact when it can be, tag-datasets only.** Since 0.24.0
  `clip_tokens` loads `openai/clip-vit-large-patch14`'s tokenizer (the `tokenizers` package,
  one small download, tried once per process) and counts exactly, BOS/EOS included; offline it
  falls back to the estimate and the report says which. `tests/conftest.py` pins the fallback
  so the suite never touches the network. `estimate_clip_tokens` approximates CLIP BPE as ~1.3 tokens/word + one per comma + 2 for
  BOS/EOS and rounds up, erring high so it fires a little early rather than missing a truncation.
  `analyze_pairs` only applies it (limit 77) when the captions look like tags — SDXL/Illustrious/
  Pony are the CLIP encoders that truncate; prose targets T5/Flux (512 tokens) and is never
  nagged.
- **Face checks are advisory and characters-only.** `faces.check_shots` returns `{}` on any
  failure (no cv2, offline, no face in the references), so a generation never fails on it, and
  the UI gate reads the header's saved dataset type. SFace's 0.363 cosine was confirmed on a
  local Fibo set: the same identity scored 0.62 to 0.92 (profiles included), a different face
  0.25. A face-crop square is 1.9x the face height, so only close-ups and high-resolution photos
  yield one at 512 px or more; full-body 4 MP shots don't. `faces.detect` drops faces under
  `MIN_FACE_HEIGHT` (4% of the image height): background faces (a framed portrait, a passer-by)
  measured 1.6-2.0%, the smallest subject face in a full-body shot 6.9%. Without it, a shot
  whose own face went undetected was scored on a 40 px wall portrait and flagged. The models download from
  `opencv/face_detection_yunet` and `opencv/face_recognition_sface` on first use.
- **The sparkle check is a port, not a re-derivation.** `quality.sparkle` is the krea2 pipeline's
  matcher (a soft four-point star template in the bottom-right 15%, scored 0.83 to 0.90 on real
  marks), threshold 0.81. A hard-edged synthetic star scores lower (0.77), so the test draws a
  blurred one.
- **Find & replace backs up before it writes.** `caption_replace.apply` copies every changed
  sidecar into `<folder>/.caption-backup/<timestamp>/` first; a dot folder is never listed as
  images or exported. Undo restores the newest backup and deletes it.
- **The ④→⑤ caption/model sanity check is advisory, driven by `ModelPreset.expects_tags`.**
  SDXL-family presets (SDXL base + the Pony/Illustrious/NoobAI `<<FILL>>`, ai-toolkit and kohya)
  set `expects_tags=True`; the flow-matching prose presets leave it False.
  `caption_lint.folder_caption_kind()` classifies the exported dataset's captions (tags|prose) and
  `trainer_configs.caption_mismatch_warning()` warns at ⑤ when they don't fit the chosen base
  model (prose→tag-model, or tags→prose-model). It never blocks; it points the user back to ③.
  Detection is done on the *actual* captions, so it holds even if `metadata.json` is absent.
- **`metadata.jsonl` is written for every export.** `package_dataset` emits the HuggingFace
  `imagefolder` sidecar (`{"file_name","text"}` per image) alongside `metadata.json`, so the
  dataset also loads via `datasets.load_dataset("imagefolder", …)`. `metadata.json` also records
  `dataset_type` and a detected `caption_style` (unless the caller passed one). `.txt`-based
  trainers ignore the jsonl; it carries captions only, no secrets.
- **kohya sd-scripts uses a different dataset layout from musubi.** Even though musubi is a
  kohya fork, sd-scripts wants `[[datasets.subsets]]` with `image_dir` (not musubi's
  `[[datasets]]` + `image_directory`), so `render_kohya_toml` is its own renderer. SDXL base
  is a runnable HF id; a family checkpoint (Pony/Illustrious/NoobAI) is a user-local `<<FILL>>`.
  `kohya_command` threads every hyperparameter from the `TrainConfig` and uses
  `sdxl_train_network.py`. Verified by unit tests on the rendered text, never a live run.
- **SDXL is not flow-matching.** The ai-toolkit renderer used to hardcode `noise_scheduler:
  flowmatch` and `guidance_scale: 4`, correct for Flux/Qwen/Z-Image but wrong for SDXL (wants
  `ddpm` and CFG ~7). Those three knobs live on `ModelPreset` (`noise_scheduler`/
  `sample_guidance`/`sample_steps`) with the old values as defaults, so every existing preset
  renders byte-identically and only SDXL overrides them. `guidance` is formatted `:g` so `4.0`→`4`.
- **HF publishing is opt-in and private by default.** `hf_publish.publish_dataset` never runs on
  its own — it needs an explicit UI button click or the CLI `--publish-hf` flag.
  `create_repo(private=True)` unless the user deliberately unchecks it; the write token comes only
  from `HF_TOKEN` (env/.env) and is never written to disk. `normalize_repo_id` validates the id
  (I/O-free, unit-tested) and the missing-token / missing-folder guards fail fast *before*
  `huggingface_hub` is imported. Only files inside the dataset folder are uploaded.
- **`zip_dataset` arcnames are derived from the folder, never absolute.** Entries are stored
  under `<dataset-name>/…` and the archive is non-clobbering (`-2.zip`, …) — no path-traversal
  surface because we only ever add files found *inside* the packaged dataset dir.
- **ComfyUI stops answering HTTP while it swaps models, and the job is fine.** The first full live
  run lost 2 of 24 shots to `httpx.ReadTimeout` on a `/history` poll while ComfyUI was loading
  weights; the retry then queued the same job twice. `comfy_api.run_prompt` now tolerates
  `MAX_STALLED_POLLS` consecutive failed polls before giving up, and `ComfyUIEngine.generate` turns
  any `httpx` error (upload, poll, fetch) into a per-shot `GenerationError`, never a crashed run.
  A job that outlives its timeout raises `ComfyTimeout` and is **not** retried (0.22.1): it may
  still be running, and the retry queued a second copy behind it.
- **ComfyUI caches model combo lists**; a freshly downloaded model file may need a ComfyUI
  restart before the bundled workflows validate.
- **Model filenames are configuration — all of them.** The bundled workflow JSONs are patched at
  load time from settings (`LDS_QWEN21_MODEL`, `LDS_FIBO2_MODEL` etc.; per-template ones in
  `_TEMPLATE_MODEL_INPUTS`; a bare filename also matches a unique file in a subfolder), so users don't edit JSON to match their
  filenames. `comfy_api._MODEL_INPUTS` is keyed by the loader's *input name*, which is unique per
  class across every bundled template; `UpscaleModelLoader` is the one exception and is mapped
  positionally through `_UPSCALE_SETTINGS`. Anything **not** in that map is a filename the user
  cannot fix from `.env` and that `doctor` cannot check — the old `qwen_edit.json`'s `clip_name` and
  `vae_name` were exactly that for four releases, and the symptom was ComfyUI's own opaque
  *"Value not in list: … (list of length 10574)"*. `tests/test_comfy_api.py` now fails if any
  model-file-looking input in any template is unreachable from the map, or if a mapping names a
  setting that doesn't exist. Adding a template = adding its filenames here, to `config.py` and to
  `.env.example`.
- **`cli.py build` preflights the local engine before it preprocesses.** The ComfyUI engine only
  tests reachability in its own constructor, which `build` doesn't reach until after a full
  (often GPU-bound) preprocess pass. `_preflight_comfyui` runs `server_status()` +
  `check_comfyui_models()` at the top instead. Unreachable aborts with the fix and
  "Nothing was preprocessed"; a model-name mismatch only *warns*, because that check covers every
  bundled template including ones the run may never submit. Since 0.22.0
  `check_comfyui_models(engine)` takes the local engine key and skips the other local model's
  template; without one (plain `doctor`) a local model's missing files are reported only when
  neither local model is complete. Quick build's readiness line passes its engine too (before
  0.22.0 it tested `not ok` on a check that only ever sets `warn`, so it never showed a model
  problem).
- **Trainer configs are derived from the dataset, not from constants.** `dataset_stats.inspect()`
  reads image count/dimensions (Pillow header parse only) so training scales with the set and
  buckets come from the images that actually exist. Only config keys attested in each trainer's
  own examples are emitted — inventing plausible keys produces configs that fail hours into a run.
- **⑤ counts epochs, not steps (0.18.0).** An epoch is the unit you compare: every trainer saves
  one checkpoint and renders one sample set per epoch, so "pick the best checkpoint" means "pick
  an epoch". Each preset carries `epochs` (16 for ai-toolkit/musubi/kohya, 12 for Fizgig Krea 2,
  30-55 for Fizgig's others per its docs). Plain epochs undertrain a small set (24 images × 16
  epochs = 384 steps), so **Repeats = 0 means auto**: `suggested_repeats()` picks the repeats
  that bring the run near `target_steps` (n × 75, clamped 1000-4000 - the old steps rule, now a
  target). A model preset can carry its own `target_steps`, which wins (0.23.0: Krea 2 aims at
  2000 on both ai-toolkit and Fizgig, because a 2000-step Krea 2 character run scored
  0.672 against 0.619 at 800 in a same-subject A/B; more steps helped, a larger resolution did
  not). Fizgig's other presets aim at `FIZGIG_TARGET_STEPS` (800): its adaptive LR learns a
  character in 560-890 steps, and the Fizgig Krea 2 preset is rank 32 / alpha 32 at 12 epochs,
  the recipe that trained a long run of Krea 2 character LoRAs and beat LoKr and Prodigy in an
  A/B (0.22.0; it was the GUI default, rank 8 at 30 epochs, repeats always 1). Most sets still
  land on 1 repeat at Fizgig's 30-55 epochs; a 3-image set gets 22. ai-toolkit counts steps, so its YAML
  gets `steps = epochs × steps_per_epoch` and saves/samples every `steps_per_epoch`.
  `exposure()` is the one formula; ⑤'s live exposure line shows it and warns below 400 or above
  6000 total steps.
- **Every config ships a validation pack (0.18.0).** `write_configs` writes
  `validation/validation_prompts.txt` (8 fixed prompts per dataset type; the character set has a
  close-profile prompt since 0.22.0), `validation.md` (how to
  pick the epoch, inference settings, held-out photos) and `validation_scores.csv` (a row per
  epoch × prompt), all sampled at `VALIDATION_SEED` so between epochs only the LoRA changes. They
  live in a **subfolder** because every trainer pairs `NN.txt` with `NN.png` in the dataset
  folder; a `.txt` beside the images is one bad glob away from being read as a caption. musubi
  and sd-scripts take per-line `--w --h --d` (+ the preset's `sample_line_args`); Fizgig and
  ai-toolkit take plain prompts. musubi Krea 2 samples through `--turbo_dit` at `--l 1 --s 8`,
  which needs the text encoder in the train command — it only renders samples.
- **Provenance rides in the PNG, not a side file (0.18.0).** ① writes a `dd_source` tEXt chunk
  (`name, w, h, captured, restored, isolated`). It survives ③ (sidecars only) and ④ (`copy2`),
  and sits before IDAT, so `inspect()` reads it from the header without decoding pixels. That is
  how ⑤ can name the photos that were upscaled at ① (`photo.jpg (580px)`) and how ④ tells
  a real photo from a generated shot. Generated shots carry none and count as native size.
- **Held-out photos sit beside the dataset, never in it (0.18.0).** ④'s "Hold out N" copies the
  N largest real photos (by original area — the best likeness yardstick) to `<dataset>-heldout/`
  with numbered names, and records them in `metadata.json["heldout"]`; ⑤'s `validation.md` lists
  them. Only photos with provenance qualify (a generated shot is no test of likeness) and at
  least one image always stays in training. The dataset naming loop skips a name whose
  `-heldout` sibling exists, so a stale held-out folder never pairs with a new dataset.
- **Training copies keep their background; only ②'s reference is isolated (0.19.0).** Real
  photos used to be cut onto white for training too, and a LoRA learns a white void as part of
  the subject. ① now writes the training copy with its own background and, with isolation on,
  an isolated copy to `prepped/refs/` that ② generates from. `list_images` is non-recursive, so
  ③, ④, the ILB hand-off and dataset stats never see `refs/` (a test pins this). ②'s "isolate
  generated angle shots" is a separate option, default off, for the same reason.
- **A failed isolation costs the reference its cut-out, never the photo (0.20.0).** Before,
  SAM3 finding no subject skipped the image outright, training copy included; on the
  acceptance pair it dropped the sharpest photo. Now ① writes the training copy as usual and
  puts the whole photo in `refs/`, so ② still uses it (background and props included), and ①'s
  and ⚡'s notes name it. Other errors (a crash, ComfyUI down) still fail the image. The builtin
  backend also retries `person` when the default `character` finds nothing: SAM3 reads
  "character" as a drawn figure and scored 0.0 and 0.06 on two real photos where "person"
  scored 0.98.
- **Identity policy decides whether clothing is part of the subject (0.19.0).** "Identity only"
  (default) dresses each character shot in a different random outfit and tells the captioner to
  describe clothing, so the trigger learns the face and body, not one outfit. "Signature
  costume" leaves outfits blank and tells the captioner not to describe the costume, so the
  trigger carries it. The clause is appended in `CaptionerSpec.prompt_for` for characters only;
  an empty policy keeps the tuned templates verbatim. Recorded in metadata.json.
- **Framing is a Shot field, and coverage counts what was requested (0.19.0).** Two emotions
  became tight face crops and two poses waist-up, so a default plan spans four framing tiers.
  Since 0.22.0 three close-ups also turn the head (serious: three-quarter, contemplative: right
  profile, sad: left profile): a full-body turnaround's face is too small to teach a side-view
  likeness (a synthetic full-body left view scored 0.37 ArcFace in the krea2 pipeline), and a
  set without close profiles trains a LoRA that draws a profile prompt as a three-quarter view.
  The character validation pack probes it with a close-profile prompt. The local prompts name
  the image edge the face points to: "seen directly from the right side" drew the same
  left-facing profile as the sad shot on Fibo, while "turned toward the right/left edge of the
  image" gave opposite sides on Fibo and Qwen (live check, two seeds). Both models land between
  three-quarter and full profile. Since 0.23.0 the "surprised" close-up is a calm neutral front
  view with the lips closed: in the krea2 A/B a face set with unsmiling, neutral slots scored
  0.692 against 0.648 without them, and a LoRA trained on smiles and open mouths draws them
  everywhere.
  ②'s coverage panel counts the kept shots by framing, turnaround view, expression and outfit
  from the plan's own fields, labelled "requested, not verified" (imported photos count as
  unknown). Dominance is checked on the turnaround views and expressions only, and only for a
  group of 5 or more: on a coarse view split every character plan is front-heavy by design.
- **The full-body warning is a geometry check, not a model (0.19.0).** A subject mask touching
  the bottom 2% of the isolated reference means the legs are off-frame; when every reference is
  cut off, ① and the CLI warn that full-body shots will invent them. Without isolation there is
  no mask, so no check.
- **Gemini gets a per-shot aspect and at most its character-reference limit (0.19.0).** Standing
  turnaround views ask for 2:3 and close-ups for 1:1; poses keep the reference's aspect (a
  crouch or a lying pose squeezed into 2:3 loses the body). `image_size` is left at the 1K
  default. References stop at 4 (5 for Pro): every reference is the same person, and past the
  model's character limit more copies add cost, not likeness.
- **The anchor shot is a chain root for the whole plan (0.19.0).** With "Anchor shot" on, the
  front full-body view (`angle-front`) runs first from every reference, then leads each other
  shot's references; a chained view still leads its own shot, followed by the anchor and the
  originals. It reuses the chain mechanism; a plan without `angle-front` has no anchor.
- **Local ② defaults to one reference at 1536, anchor off (0.19.0 A/B).** RTX 5090, eight of
  the hardest character shots (back, front, low and right views, two expressions, seated,
  walking) from two poor phone photos: a 3000×4000 one with a spoon's shadow over one eye and a
  plate in hand, and a 580 px JPEG cut at the hips. No held-object exclusion, same seeds. Median
  ComfyUI time per shot: 11.6 s at 1024 with one reference, 27.2 s at 1536 with one, 48.5 s at
  1536 with two.
  - A second reference cost 1.8x and made the set worse: the low-resolution photo pulled the
    outfit around (a grey top on the back view) and the plate came back in two shots, not one.
    An extra reference helps only when it adds information at comparable quality.
  - 1024 is 2.3x faster but redrew the plate in two shots and changed the outfit on the front
    view. 1536 follows the reference more closely, so it stays the default.
  - The anchor gave the most consistent set (one outfit throughout, no plate anywhere) because
    that run's front view came out clean. It copies whatever the front view gets, though: the
    1024 run's front view held the plate, and anchoring on it would have put the plate in every
    shot. The eye shadow carried through with or without it. So it stays opt-in and its tooltip
    says to check the front view first.
  - Re-isolating angle shots would not have removed the leaked plate: SAM3 keeps a held object
    as part of the subject. Naming it in ①'s exclude prompt is the fix.
  - Neither input can supply what it never showed: everything below the hips and the shadowed
    eye are invented or copied, whatever the settings.
  - Local Qwen-Image 2.1 copies a shadow across the face: 10 of a 24-shot acceptance
    set (0.20.0) carried the spoon's shadow over one eye, where the 0.17.3 cloud runs on the same
    photos showed it in none. Two follow-up probes, same seeds: a positive phrase ("her face is
    evenly and softly lit, with both eyes clearly visible") cleared it on one of two shots, so it
    was not added to the prompts; anchoring on that clean front view cleared it on a close-up
    but collapsed all three full-body shots onto the front view's stance over a garbled
    background (the 0.19.0 anchored angle-low did the same). So the advice for an obscured face
    is Cloud, not a setting. The 0.20.0 cloud acceptance run (Auto → Nano Banana 2.1, same two
    photos, identity policy, "plate, spoon" held) bore it out: 24 of 24 generated, no shadow,
    plate or spoon in any shot, glasses on every visible face, back and low views recognisable,
    all four framing tiers present. Its one weakness: close-ups get no outfit by design
    (`wardrobe.OUTFIT_SHOT_KINDS`), and all seven came back in the same black top. The captions
    name the top, which keeps it off the trigger.
- **Quick build is the stage functions with defaults, not a second pipeline (0.20.0).**
  `pipeline.build_start` (① then ②) and `build_finish` (③, ④, and ⑤ through
  `trainer_configs.default_config`) hold the whole orchestration; `cli build` and the ⚡ tab
  both call them, so a fix lands in both. The split is the review point: the user unticks bad
  shots between the two calls. Defaults chosen for poor inputs: the highest-resolution source
  leads ②'s references (it sets the local output shape); a held-object field feeds ①'s exclude
  prompt; a photo ① enlarged more than 1.33x starts unticked (`UPSCALE_UNTICK`, a LoRA learns
  upscaling blur as texture) but still serves as a reference; a tag-trained base model gets tag
  captions; a blank trigger is made from the name and written back to the header.
- **The optimizer defaults to AdamW8bit; Prodigy is the one alternative (0.18.1).** AdamW8bit is
  the default and the validated recipe in ai-toolkit's UI, musubi's examples, sd-scripts and
  Fizgig. Prodigy is offered because it removes the learning-rate guess: it runs at lr 1.0 with
  its README's diffusion advice (`weight_decay=0.01, use_bias_correction, safeguard_warmup`).
  ai-toolkit ships `prodigyopt`; sd-scripts (`Prodigy`) and musubi (`prodigyopt.Prodigy`, its
  module-path form) need `pip install prodigyopt`, which ⑤ says. Fizgig is AdamW8bit only: it
  removed Prodigy because a self-tuning LR fights its adaptive LR. Adafactor, Lion and Automagic
  are left out: for a LoRA the optimizer state is small, so their memory savings buy little, and
  each needs its own LR recipe.
- **Fizgig is a ⑤ target, not a launch (0.18.0).** It reads musubi's `dataset.toml` shape, so
  `render_musubi_toml` serves both; `arch` holds its `--family` (`krea2` / `qwen_image21` /
  `klein`). The command is its three `cache`/`train` steps from `docs/CLI.md` with `<<FILL>>`
  model paths, `--precision auto --blocks_to_swap -1` (what its GUI does) and 1024 samples (it
  warns smaller previews undersell a checkpoint). Preset knobs — adaptive LR, EMA, rank 8,
  `--speed_lora`/`--training_adapter` — follow its per-family presets.
- **`musubi_command()` takes the whole `TrainConfig`, not just the `ModelPreset`.** It previously
  took the preset alone and hardcoded `--network_dim 16` / `--max_train_steps 2000`, so every
  ⑤-tab slider was silently discarded. Regression-tested in `tests/test_trainer_configs_0_4_0.py`.
- **Emitted configs are verified by unit tests on the rendered text, never by a live training
  run.** The ⑤ tab says so. Don't imply otherwise.
- **ai-toolkit configs are one-command; musubi configs are not.** ai-toolkit emits a fully
  runnable `config.yaml` (model is a HF id → `python run.py config.yaml`). musubi's `dataset.toml`
  is complete, but its invocation needs the user's local DiT/VAE/text-encoder paths, so the
  command carries `<<FILL: ...>>` paths. The UI says so; it is not faked as one-click.
- **musubi needs three commands and a per-architecture network module (0.17.3).** Before 0.17.3
  the command skipped the latent and text-encoder cache steps (training fails without them) and
  passed `networks.lora` for every model; each architecture has its own (`lora_qwen_image`,
  `lora_flux_2`, `lora_zimage`, `lora_krea2`, …). `ModelPreset` now carries the module, the
  version flag, the text-encoder flags and the timestep args, copied from each model's
  `docs/<prefix>.md` example in musubi-tuner; `tests/test_trainer_configs.py` pins them.
- **ai-toolkit keeps every checkpoint.** `max_step_saves_to_keep` was 4, so a long run deleted the
  early checkpoints, which are often the best likeness. Since 0.18.0 it is `epochs` (one save per
  epoch).
- **Train LoRAs on the base checkpoint, never a Turbo/distilled one.** Krea 2 trains on
  `krea/Krea-2-Raw` (arch `krea2`; `krea` was never an ai-toolkit arch). A test fails if any
  preset path contains "turbo".
- **Trainer model registry is curated, not exhaustive.** Where a model's canonical HF id or musubi
  script isn't something we can guarantee, the preset carries a `<<FILL>>` placeholder so the
  emitted config is honest rather than silently wrong.
- **Sharpness is advisory.** `quality.py` labels blurry shots (`⚠ blurry (score)`) in the curate
  gallery and lists them at export; it never deletes or blocks. Threshold is tunable via
  `LDS_SHARPNESS_BLUR_THRESHOLD`.
- **The outfit column is applied at generation time.** `apply_wardrobe()` folds a shot's outfit
  into both prompts just before the engine runs (idempotent), so the column stays functional even
  if prompt cells were hand-edited. Default shots leave outfit empty to avoid identity drift.
- **`user_settings.json` holds no secrets.** Trainer install paths, last hyperparameters, and the
  custom endpoint (URL/model/key-env-NAME/spacing) live in `.cache/user_settings.json`
  (gitignored). API keys never go there — only the *name* of the env var that holds the key.
- **Gradio only serves whitelisted paths.** The galleries display images the app writes to
  user-chosen output folders, which can be on any drive. Gradio refuses paths outside the CWD/temp
  by default, so `demo.launch(allowed_paths=...)` is fed the configured run/dataset roots plus
  every present drive root. This is acceptable only because the server binds to localhost with no
  auth (see Security posture).
- **User-entered output paths are validated.** `_validate_out_dir` in `app.py` rejects paths with
  characters the OS forbids (`< > : " | ? *`, control chars) with a friendly message, and the
  generate/export handlers wrap writes in `try/except OSError` — a bad path surfaces as a GUI hint,
  not a raw traceback.
- **Export sample caption is deterministic and empty-aware.** `do_export` sorts the numbered `.txt`
  files (excluding `README.txt`), shows the first non-empty one, and explicitly flags when captions
  are empty — so a blank-caption bug is visible instead of looking like a UI glitch.
- **Export is selection-gated, path-keyed.** ④ requires "Load & preview" before export; the
  `CheckboxGroup` value is the full image path (not a `gr.State`), so identically-named files in
  different folders never collide and the stage stays stateless. `resolve_export_items()` is the
  single scan/classify seam shared by the UI and `cli.py export`; a checked image with a missing/
  empty caption is skipped and reported, never silently dropped or fatal.
- **`device_map="auto"` shards a model across every visible GPU — never pin SAM3 or a
  captioner to it on a multi-GPU box.** A 2-GPU machine crashed preprocess with "Expected all
  tensors to be on the same device, but found at least two devices, cuda:0 and cuda:1" because
  accelerate split SAM3 across both cards and the forward pass mixed them. SAM3 fits any single
  card, so `isolate.py` now loads it via `from_pretrained(...).to(config.torch_device())` instead
  of `device_map="auto"`. Local captioners *can* legitimately need more than one card, so
  `captioner.py` keeps `"auto"` when `torch.cuda.device_count() <= 1` (offloads whatever doesn't
  fit) and pins to a single device only when there are two or more — trading automatic sharding
  for crash-safety on multi-GPU boxes. `LDS_TORCH_DEVICE` (`config.torch_device()`) overrides
  either path (`cuda:1`, `cpu`, …) for a user who wants to pick the card themselves.
- **A failed ComfyUI combo-list lookup must never be cached.** `comfy_api._combo_options` used to
  cache a timed-out `/object_info` call as an empty list — `/object_info` stalls while ComfyUI is
  busy — which permanently disabled filename matching for the rest of the process; every later
  graph then sent the raw (unmatched) value and ComfyUI rejected it with an opaque "Value not in
  list: ... not in (list of length 10574)". Only successful lookups are cached now (empty results
  re-fetch on the next call), the timeout is 30s, matching falls back to a case-insensitive
  compare (Windows paths vs. ComfyUI's exact-case list), and — new behavior — **an unmatched
  filename now raises** `ComfyError` naming the `LDS_` setting to fix and the closest installed
  filenames (via `difflib`), instead of silently sending a value ComfyUI will reject anyway.
  Applies to LoRA/checkpoint/UNet inputs and `UpscaleModelLoader` alike.
- **Gradio floor is 6.30 (0.21.0).** 0.12.1-0.20.1 capped `gradio<6` because on 6.20.0 the
  components fed by `demo.load` in tabs 2 and 3 stuck under a loading overlay that never cleared. On
  6.30.0 every tab loads clean with the same code (checked in a browser, no spinner left on any
  tab), so the cap went with the 0.21.0 security update: Gradio 5 had open CVEs fixed only in
  6.x, and it held Pillow and Starlette on vulnerable versions. The floor is the first tested
  6.x, not 6.0: do not lower it below 6.30 without re-checking tabs 2 and 3 in a browser.
  **0.22.1 raised it to 6.32**, the first Gradio that allows Pillow 13 (`pillow<14`); every tab
  was re-checked in a browser on 6.32.0.
- **Alpha cutout is builtin-backend-only and is never auto-filled into ②.** `isolate_builtin`'s
  `alpha_cutout` flag composites the subject onto transparency (straight alpha = the mask)
  instead of white; `isolate_subject` raises `IsolationError` if asked for alpha cutout on
  the `comfyui` backend rather than silently returning white or ignoring the flag — the
  bundled ComfyUI isolation workflows composite via core nodes onto a solid `EmptyImage`
  and haven't been extended for transparency. `crop_to_content` dispatches on `image.mode`
  (alpha>0 bounding box for RGBA, non-white heuristic otherwise) so tighten-crop still works
  on a cutout. Since 0.19.0 the cutout is the `refs/` copy (the training copy stays RGB with
  its background); it is for the user's own compositing, so ① leaves ②'s source folder alone
  when alpha is on — ② expects a white-background reference.

## Idiot LoRa Builder hand-off (④, 0.16.0)

[Idiot LoRa Builder](https://github.com/Fablestarexpanse/Idiot-Lora-Builder) (MIT, Tauri/Rust) opens
a folder of images and does the curation work this project has no UI for — virtualized grid, ratings,
bucket-aware crop, batch rename/resize. Its input *is* ④'s output, so no conversion is needed: a flat
folder of images with sidecar `.txt` captions is already a valid project over there.

`studio/handoff.py` writes the one thing the folder can't carry on its own — our judgement:

```json
{ "ratings": { "01.png": "good", "05.png": "needs_edit" } }
```

at `<dataset>/.lora-studio/ratings.json`. Every exported image is `good`; anything the existing
`studio/quality.py` (blur, exposure, contrast) or `studio/dedupe.py` (perceptual near-duplicate)
checks flagged is `needs_edit`, so its grid opens with the questionable shots already picked out.

Rules this has to keep:

- **The schema belongs to the other project.** `RatingsData { ratings: map<String, String> }`
  (`src-tauri/src/commands/ratings.rs`), keys relative + forward-slashed like its own
  `normalize_rel_key`. Its `ImageRating::from_str` maps anything it doesn't recognise to `none`, so
  a typo'd value would silently drop the whole triage rather than erroring — `tests/test_handoff.py`
  pins the vocabulary, and the sidecar was checked against a copy of those real Rust types.
- **Never overwrite an existing `ratings.json`.** That app treats a present-but-unparseable ratings
  file as an error precisely so a user's triage is never replaced; `write_ilb_ratings` raises
  `FileExistsError` rather than being the tool that defeats it.
- **Nothing is launched.** No stored executable path, no subprocess — one JSON file and the folder
  name. See *Deferred* for why.
- **A hand-off failure is never an export failure.** By the time it runs the dataset is on disk;
  `prepare_handoff()` returns its problem as a line of text and both front ends print it.
- Advisory means advisory: a check that raises costs its own findings, not the hand-off.

## Feature history (consolidated)

Rather than a per-release changelog (the git history has that), here is what the tool does today,
grouped by stage. Milestone versions are noted only where they explain a design choice.

- **① Preprocess** — restore (ComfyUI models / basic Lanczos / auto), SAM3 subject isolation
  (built-in transformers or ComfyUI, with measured over-cut fixes), optional tighten-to-subject
  crop, resize to target long-side, EXIF rotation applied. Optional alpha (RGBA) cutout output (builtin backend
  only) for external compositing workflows.
- **② Generate & curate** — curated 24-shot Character plan (angles/poses/emotions/settings) or
  18-shot Concept plan (turnaround/framing/context), Fibo 2.0 Edit Turbo (local default since 0.22.0)
  or Qwen-Image 2.1 (local, 0.17.0 - was Qwen-Image-Edit 2511 + the Multiple-Angles LoRA, graph kept
  in `comfy_workflows/legacy/`) or Gemini (cloud), chained rear views, prop exclusion, wardrobe randomizer, per-shot
  outfit column, **shot style** (match the reference's medium by default, or convert the set to
  one of eight presets / your own description), final-prompt preview, save/load YAML plans,
  sharpness + exposure/contrast advisories, per-model cost estimate. Character + Concept;
  Style never generates (buttons disabled, with guidance). Since 0.24.0: a face-likeness check
  for characters (`studio/faces.py`: OpenCV YuNet + SFace, a "face may differ" flag below cosine
  0.363, turned heads never flagged; Quick build and `cli build` leave flagged shots out), a
  Gemini sparkle-watermark flag (`quality.sparkle`), and named footwear in every random outfit.
- **③ Caption** — prose / Danbooru-tag / e621-tag styles per call; local VLMs (Qwen3-VL, JoyCaption,
  NSFW), dedicated WD + Z3D ONNX taggers, Gemini/Groq/any-OpenAI-endpoint; dataset-type framing
  (character/style/concept + Style sparse mode); tagger thresholds, rating tag, keep-underscores;
  fixed prefix/suffix, tag drop-list, skip-already-captioned; inline caption editor with
  prev/next, save-and-next, the image on screen and a done marker; caption-health
  + tag-frequency + CLIP-77-token advisories. Since 0.24.0: folder-wide find & replace with a
  preview and undo (`studio/caption_replace.py`), the exact CLIP token count when the tokenizer
  loads, and face close-up crops (`faces.write_face_crops`) added to the selection.
- **④ Export** — flat NN.png/NN.txt + metadata.json (records dataset_type + detected caption_style)
  + metadata.jsonl (HF imagefolder) + README.txt; click-to-pick selection gate preseeded with what
  ③ captioned, with near-duplicate and caption-health advisories; optional .zip; opt-in
  private-by-default Hugging Face publish; hold out N real photos as a likeness test. Since 0.23.1
  export and publish name any image whose EXIF carries a GPS location (`package.gps_warning`).
- **⑤ Train config** — ai-toolkit (one-command, incl. correct SDXL knobs), kohya sd-scripts SDXL,
  musubi-tuner, Fizgig; epochs + auto repeats + multi-resolution buckets derived from the dataset
  with a live exposure line; caption/model sanity check; a validation pack (8 type-aware prompts
  at one seed, a guide, a score sheet). Nothing is ever launched — configs + the run command are
  shown. Since 0.23.0 the ai-toolkit Krea 2 preset follows the best-scoring community config
  from the krea2 runs (rank 32, lr 2e-4, EMA 0.99, cached text embeddings, a 2000-step target,
  `trigger_word` set from the header), each verified by loading the YAML through ai-toolkit's
  own config classes; the Fizgig Krea 2 preset adds `--log_per_image_loss --per_image_lr`.
  Since 0.24.0: a OneTrainer target (Krea 2, one `onetrainer.json` at config version 14, loaded
  through OneTrainer's own `TrainConfig` with `migrate=True` to verify), ai-toolkit presets for
  MOSS-Image and MiniMax H3 (`ModelPreset.note` carries what the YAML can't say), and an opt-in
  **Attention layers only** toggle where the trainer can express it (ai-toolkit
  `network_kwargs.only_if_contains`, musubi `--network_args` include/exclude patterns, OneTrainer
  `layer_filter`); presets without a known attention filter hide it.

The **CLI** mirrors every stage (`preprocess`/`generate`/`caption`/`lint`/`export`/`build`) with
the same options and the same shared seams (`resolve_captioner_config`, `merge_tagger_overrides`,
`resolve_export_items`), so UI and CLI never drift. It also carries the two setup-facing commands
the installer itself uses: **`doctor`** (install self-check) and **`keys`** (view/set the `.env`
API keys).

- **Onboarding (0.12.0)** — the install path was rebuilt after a new user's `setup.bat` died at the
  Gemini key prompt and closed its own window. Setup now gates the Python version, pauses on every
  exit, and delegates key entry to `cli.py keys --setup`; `start.bat`/`start.sh` explain a non-zero
  exit (usually a dependency added by a `git pull`) instead of vanishing; `cli.py doctor` reports
  what is configured and what each missing key blocks. See the shell gotchas for why none of this
  lives in the scripts any more.
- **Multi-GPU + ComfyUI model-lookup + Gradio pin (0.12.1)** — community PR (marduk191) from a
  real 2-GPU Windows box: SAM3/captioners no longer crash under `device_map="auto"`
  (`LDS_TORCH_DEVICE` to override), a timed-out ComfyUI `/object_info` call can no longer poison
  filename matching for the rest of the run (and an unmatched filename now raises a named,
  closest-match error instead of ComfyUI's opaque one), and `gradio` is capped `<6` after a
  reproduced stuck-loading-overlay regression on 6.20.0. See the three matching gotchas.
- **Repo rename + usability follow-ups (0.12.2)** — `lora-dataset-studio` renamed to
  `lora-distillery` (see the rename record below) with a matching product-name rebrand
  everywhere it appeared. Plus two small parity/usability fixes surfaced while reviewing
  0.12.1: `cli.py doctor` now proactively validates every configured ComfyUI model filename
  against the live server (reuses `load_template()`'s own check, so a bad filename shows up
  at `doctor` time instead of mid-generate); and `cli.py custom-endpoint` lets a CLI-only
  user configure the custom OpenAI-compatible captioner, closing the UI-only gap noted since
  0.7.0.
- **Second rename + alpha cutout (0.13.0), final-review fixes (0.13.1)** — `lora-distillery`
  renamed to `dataset-deviser` (see the rename record below); the "LoRA" was also dropped
  from the product name since the tool covers Style/Concept, not just character LoRAs.
  New opt-in alpha (RGBA) cutout toggle at ① Preprocess, builtin-SAM3-backend only (see the
  matching Gotcha). A same-day final-review pass (0.13.1) fixed four issues the per-commit
  review missed: ① no longer auto-fills ②/③'s folder fields when alpha cutout is on (that
  output's un-masked pixels are the original background, not white — safe only as a
  terminal artifact, not as a ②/③ input); dropped `Image.fromarray`'s deprecated `mode` arg
  before Pillow 13 removes it; `.env.example` still said "LoRA Distillery"; and a deleted
  measured-rationale comment (the 2.75% figure backing `_MERGED_PROP_OVERLAP`) was restored.
- **Usability fixes (0.13.2)** — two small issues surfaced by a manual usability pass, fixed
  on request: the ⑤ Train tab's Model dropdown tooltip contained the literal string
  `<<FILL>>`, which Gradio's Markdown/HTML rendering of `info=` text silently truncated at
  the first `<` — reworded to avoid the placeholder syntax entirely in user-facing copy
  (the dropdown's own preset labels already say "(set path)"/"(edit … below)" for presets
  that need one). And `shotplan._build_cloud_prompt` emitted "with a alert expression" /
  "with a intense expression" for vowel-starting emotions — new `_indefinite_article()`
  helper picks "a"/"an" from the emotion's first letter (a plain first-letter check is
  enough for this small curated emotion vocabulary; no phonetic library needed).

- **Shot style + caption-review UX (0.15.1)** — a user fed in an illustrated reference and
  got photographic shots; the medium turned out to be hard-coded in both prompt builders
  (see the gotcha). ② gains a **Shot style** control — default **match the reference's own
  medium**, eight presets, plus free-text custom — threaded through `plan_for_type` into
  both prompt fields, the CLI (`--shot-style`/`--shot-style-text`), ④'s `metadata.json`
  and ⑤'s sample prompt (`a photo of` → `an anime illustration of`). Changing it rebuilds
  the ② table and says so, because the prompts are baked in at build time. New **👁 Preview
  final prompt** shows the exact text a row will send, since outfit, prop exclusion and
  style are all folded in at generation time and the table cell alone is not the truth.
  ③'s inline editor becomes a review pass: **◀ Prev / Next ▶ / 💾 Save & next**, the image
  being captioned shown next to the box, an `n / N` counter and a ✓ on files already done.
  Plus tooltips for 11 controls that had none. Verified end to end in a browser: style →
  plan rebuild → export metadata → generated training config.
- **Resilience, Stop and ComfyUI diagnostics (0.15.0)** — driven by a user report whose
  traceback showed one SAM3 miss killing a whole ① batch. Fixing it properly meant four
  related changes plus three defects the live reproduction turned up: ① now isolates
  per-image failures and reports each with an actionable hint; `preprocess()` is atomic so
  a failed image can no longer leave a half-processed file in the run folder; the all-fail
  path returns instead of raising (keeping the Log); and errors name the user's own file.
  A cooperative **⏹ Stop** covers ①/②/③ — it finishes the item in flight, keeps everything
  done, and resumes through the existing controls ("Generate/regenerate UNCHECKED shots",
  now plan-derived so never-generated shots are included; ③'s skip-already-captioned).
  ComfyUI failures are translated from raw JSON into one sentence, with a preflight
  node-class check and a **🩺 Check my setup** accordion running `doctor` in the UI.
  See the matching gotchas.
- **Selection-flow follow-ups (0.14.1)** — the two items 0.14.0 logged and deliberately did
  not build, now shipped on request. **Shift-click range select**: `_PICKER_SCRIPT` tracks
  the last thumbnail clicked per gallery and, on a shift-click, extends every box in between
  to match the just-clicked box's new state (the common file-manager convention) — a stale
  last index (list reloaded shorter since) is clamped, not trusted. **Auto-refresh ④ after a
  ③ inline edit**: `btn_edit_save` now chains `refresh_export_preview`, which re-flags an
  *already-loaded* ④ preview without touching the user's checked set — deliberately different
  from `load_export_preview`'s carry-based preselect, which only applies on first load. A
  no-op (`gr.skip()` on every output) if ④ hasn't been opened yet or the edited image isn't
  in a folder it's showing. `_export_scan`/`_export_counts` factored out of
  `load_export_preview` so both paths read each image's flag exactly once.
- **Selection flow + caption resilience (0.14.0)** — a manual 24-shot end-to-end run
  surfaced a cluster of related defects, all fixed together. **Selection:** thumbnails in
  ②/③/④ are now click-to-toggle with a per-image ✅/⬜ mark (the checkbox list stays, in
  sync, for keyboard/bulk use) plus Select all / none / captioned-only buttons; the ②→③
  and new ③→④ hand-off buttons switch tabs and confirm on the tab you left; captioning no
  longer re-checks the whole folder afterwards; and what ③ captioned is carried into ④'s
  preselection instead of ④ silently re-adding shots the user rejected two tabs earlier.
  **Resilience:** captions are written per image as they arrive (a 503 on image 16 used to
  discard 15 paid-for captions), transient statuses are retried with backoff on both the
  captioner and the image engine, a failed batch reports what it finished and how to
  resume instead of dumping a traceback, and the misleading google-genai dual-key warning
  is filtered at its single client factory. **Clarity:** ④'s result now states the
  checked-image denominator so "skipped" can't be read as the deselected set. See the
  Selection flow section and the six matching gotchas.

## Future ideas & enhancements

Candidate to-dos that fit the project shape (standalone stages, per-stage local/cloud choice, lazy
heavy imports, honest output). Recorded when noticed; **not** built without a green light. Roughly
ordered by benefit-to-cost.

- **Concept plan tuning from real runs (②).** One local run (Fibo 2.0, a brass pocket watch,
  2026-12) fixed what failed outright: the three back views showed the front until they said the
  object is "turned around so that its back faces the camera", the wide shot needed "taking up
  only a tiny part of the image", and in-use needed "one person's hand" (no person: it just lay
  there; "a person's hands": two watches). A second subject (a rangefinder camera, 2026-12-15)
  showed about eight front views in 18 shots. Its sides came back as front three-quarters, so
  the back views chained off them showed the lens too. Rewording the sides as the object
  "turned 90 degrees so that its front points toward the left/right edge of the image" and high
  as "from directly above, looking straight down onto its top" fixed the sides, high and the
  full back view on both subjects. Low now says "from ground level ... the horizon low in the
  image" (a modest gain). Fibo will not crop tight: detail and close came back
  as the whole object front-on after two rewordings ("a macro photograph so magnified that only
  one small area ... fills the whole image", "so near that its ends are cut off"). They differ
  from front and full only in setting and light, so on engine `comfyui` (Fibo) the pipeline
  now cuts them from the centre of what it draws (`pipeline.LOCAL_CROPS`: detail keeps 45% of
  each side, close 65%; about 920 and 1330 px at 4 MP). Keyed by shot id, not a plan column,
  so the stage 2 plan table needs no new field; a renamed row is not cropped. A centre crop assumes the
  object is centred, which held on both subjects. Qwen-Image 2.1 and Gemini are not cropped
  (untested). The camera's back-left still showed the lens once, and the cloud wording is untested.
- **Resolution normalization at export (④).** *Partly answered in 0.16.0.* The measuring half —
  "would the trainer have to upscale these?" — now ships as `DatasetStats.upscale_note()`, shown in
  ⑤'s bucket line (idea borrowed from Idiot LoRa Builder's crop tool, which shows the same verdict
  per crop). The *transforming* half (pad-to-square / center-crop) is still open and still wants its
  own design pass: it mutates pixels, and the advisory covers the case where knowing is enough.
- **Strip photo metadata before a publish (Export).** Export copies JPEG/WebP bytes verbatim, so a
  phone photo exported without Preprocess keeps its EXIF, GPS included, and an HF publish uploads it.
  Stripping on export would re-encode (a quality cost) or need a lossless EXIF rewrite. The cheap
  half shipped in 0.23.1: export (UI and CLI) and HF publish name the files carrying GPS before
  anything is shared. Stripping stays open; revisit if users publish raw phone photos.
- **A/B Nano Banana 3 for Auto (②).** `gemini-nano-banana-3` (December 2026, the same price as
  2.1) is in the price table and can be picked, but Auto's order rests on an A/B it was not in.
  Run the 0.17.3 comparison with it before moving it up `IMAGE_MODEL_PREFERENCE`.
- **Attention-only defaults from an A/B (⑤).** 0.24.0 ships the toggle off everywhere; the
  likeness evidence for it is anecdotal and per-model. Turn it on for a preset only when an A/B
  on that model shows a gain.
- **ComfyUI-backend alpha cutout.** The `alpha_cutout` toggle at ① (0.13.0) is builtin-SAM3-only —
  the bundled ComfyUI isolation workflows would need a graph change (a core alpha-join node) to
  support it. Revisit if a ComfyUI-only user asks for it.

## Repo rename: lora-dataset-studio → lora-distillery (0.12.2)

Recorded 2026-07-27 as an open decision, resolved 2026-07-28.

`lora-dataset-studio` was a crowded name: `perfectgf/lora-dataset-studio` was created 2026-07-05 —
six days before this repo — with ~99 stars, and four other repos shared the name. That project is
a whole-lifecycle workbench (in-app/cloud training, an Image Bank, scraping, a Test Studio with
checkpoint ranking), which is **precisely** the scope the Deferred section below rejects on
purpose; the differentiation was real, but the name collision made it invisible in search.

Renaming was cheap at the time: 0 forks, 0 issues, 3 stars, nothing published to PyPI
(`pyproject.toml` has no `[project]` table). The project (and its product display name, "LoRA
Dataset Studio" → "**LoRA Distillery**") were renamed together across the repo, README, in-app UI
title/header, CLI/doctor output, and generated-file provenance strings (dataset `README.txt`,
trainer-config comments, HF commit messages) so nothing keeps saying the old name.

**Existing clones keep working.** GitHub permanently redirects the old URL for the web UI,
`git clone`, `git fetch` and `git push`, so anyone who already cloned can `git pull` as normal —
verified after the rename. Three things this depended on getting right:

- **Never create a new repo under the old name** in the same account — that is the one action
  that would have broken the redirect. (Nothing has been created there.)
- `update_check.py`'s `GITHUB_REPO` constant was updated to `EnragedAntelope/lora-distillery` in
  the same commit as the rename — `httpx` does not follow redirects by default, so anyone still on
  an older version won't see an update banner until they pull the commit with this change. That is
  expected, one-time friction, not a bug.
- **Kept the `LDS_` env prefix** unchanged. Renaming it would have silently invalidated every
  existing `.env` for no user benefit.

## Repo rename: lora-distillery → dataset-deviser (0.13.0)

Recorded 2026-07-29. A colleague pointed out that "distill" has a specific, different
meaning in AI (knowledge/model distillation — training a smaller model to mimic a larger
one), which is not what this tool does: it builds a LoRA training dataset from one
reference image, it does not distill a model. The 0.12.2 name was well-intentioned (it
resolved a real collision) but wrong on the merits.

Landed on **Dataset Deviser** (repo slug `dataset-deviser`) after a fresh brainstorm,
verified clean via GitHub repo search against several alliterative candidates
(`dataset-drafter`, `reference-refinery`, `angle-architect` were also clean; Deviser was
the maintainer's pick — originally suggested by the colleague who flagged the "distill"
problem). This rename also **drops "lora" from the name**: the tool already covers Style
and Concept datasets, not just character LoRAs, so a LoRA-specific name was already
slightly too narrow.

Same cheap-to-rename profile as before (minimal stars, no forks, nothing on PyPI). This is
now a **two-hop rename** (`lora-dataset-studio` → `lora-distillery` → `dataset-deviser`);
the redirect chain was verified to still resolve end-to-end after this hop (`git ls-remote`
against the original `lora-dataset-studio` URL succeeded). The same three things that
mattered for the first rename still apply:

- **Never create a new repo under any of the three names** (`lora-dataset-studio`,
  `lora-distillery`, `dataset-deviser` once it's the current one — trivially true — but
  also never re-create either of the two old names) in this account.
- `update_check.py`'s `GITHUB_REPO` constant was updated in the same commit as the actual
  `gh repo rename` call.
- **Kept the `LDS_` env prefix unchanged** — same reasoning as last time: renaming it would
  silently invalidate every existing `.env` for no user benefit.

## Deferred (with rationale)

Considered and deliberately **not** pursued, with the reason each stays out.

- **A Fizgig per-epoch look-score report (0.24.0).** Listed as a Future idea on the belief that
  Fizgig writes `fizgig_look_scores.json` per training run. It doesn't: that file is the Look
  Filter of Fizgig's dataset-prep step, scored once per image before training, so there is no
  per-epoch signal to read. The validation pack's score sheet stays the way to pick an epoch.

- **A type checker (mypy / pyright) in CI (0.16.0).** Raised as a gap — CI runs `ruff` only,
  while the codebase is annotated throughout. Measured before deciding:
  `mypy --ignore-missing-imports studio/ app.py cli.py` reports **25 errors and zero real
  defects**. They are lazy-initialised module globals typed `None` (`studio/tagger.py`,
  `studio/captioner.py` — the whole point is that the heavy model loads on first use),
  Pillow's resampling constants (`Image.LANCZOS` and friends are re-exported aliases the
  stubs don't carry), Gradio stub invariance (`list[str]` vs `list[str | int]`), and
  narrowing mypy can't follow out of a comprehension (`[r for r in results if r.path]`).
  Adding it to CI buys ~25 suppressions and a standing maintenance tax for no bug found.
  Re-measure if the number of *real* findings ever changes; the command above is the test.
- **Relocating the default export `output_root` out of the repo root.** `datasets/` next to
  the app is discoverable, and it is gitignored. The only cost is a maintainer smoke-test
  leaving an untracked folder — while moving the default would silently change where
  existing users' datasets land. The gotcha is cheaper than the migration.
- **`.gitattributes` line-ending work for the bundled workflow JSONs.** Raised on the theory
  that CRLF could reach ComfyUI's parser. It can't: `comfy_api` reads each template with
  `json.loads` and POSTs the resulting Python object, so the file's bytes never leave this
  process. And `git ls-files --eol` shows every tracked text blob already stored as `i/lf`
  under the existing `* text=auto`. Nothing to fix.
- **Launching Idiot LoRa Builder (or any app) from ④.** Its own *Send to Fizgig* does exactly this,
  and it was the obvious way to make the 0.16.0 hand-off feel finished. Out anyway: it means storing
  a user-configured executable path and spawning it, which is the only real security surface in the
  whole feature, and this tool does not run other programs for you. Writing the sidecar and naming
  the folder gets the same workflow with none of it.
- **Porting Idiot LoRa Builder's crop tool / face-anchored framing (①/④).** The crop UI is the best
  thing in that project and Gradio cannot host it — no canvas, no drag handles, no virtualized grid.
  Face anchoring additionally wants a YuNet ONNX model and its download plumbing. If a face model
  ever lands here it should arrive for the identity-drift guard above and pay for both at once.
- **Three-state ratings (good / bad / needs edit) in our own ②→③→④ selection.** Selection here is
  binary on purpose and carries between three tabs; a third state would have to mean something at
  every carry point. The hand-off already speaks that vocabulary at the boundary, which is where it
  is actually useful.
- **Bulk caption find & replace (③).** Genuinely useful and cheap to write (pure string logic), but
  it bulk-writes `.txt` sidecars, so it needs an undo and a dry-run preview to be safe. Its own
  change, its own QA — not a rider on the hand-off.

- **Synthetic generation for Style datasets (②).** Permanently out, not deferred. Generation copies a
  *subject* from a reference; a style is the property you'd have to already have in order to copy it,
  so the honest workflow is to collect images that share the look and start at ③. ② is disabled for
  Style rather than quietly producing character shots.

- **Krea2 Identity Edit and Flux-2 Klein 9B as ② generation engines.** Both were built and
  tested against a live ComfyUI (2026-08-01) and both failed the actual task. Krea2's
  identity-edit LoRA preserves identity by anchoring to the source image's *structure*, so
  it re-stages a scene (new background/clothing/lighting) but will not rotate the subject —
  "change camera angle" prompts returned near-duplicates of the source, and a reference-
  sheet prompt returned a grotesque mashup. Klein 9B img2img with core nodes reached
  "recognisable but not dataset-quality"; closing the gap needs third-party identity
  packs (IdentityFeatureTransferFinal / Multi ReferenceLatent), which the core-nodes-only
  rule for bundled workflows rules out. **Qwen-Image 2.1 replaced 2511 + the Multiple-Angles LoRA
  in 0.17.0** after a live A/B (faster, lighter, better identity and medium on poses/emotions);
  don't re-evaluate Krea2/Klein without a new capability to test. (Full test log kept locally, not in the repo — it is machine-specific.)

- **In-app / cloud training launch, Test Studio / checkpoint ranking, Merge Lab.** These cross the
  "never launch training" line this tool holds on purpose — launching is fragile across trainer
  venvs/CUDA setups. Configs + saved paths + the shown run command cover the workflow. The command
  is displayed, never executed.
- **Web scraping of training images.** Carries rights/ToS liability we don't want to put one click
  away. (For sourcing, the README points to the author's separate video-frame extractor tool.)
- **Inpainting occluded regions.** Where a prop physically covers the body, isolation leaves a real
  hole; the honest fix needs a generative edit pass per source. The app has the machinery
  (Qwen-Image 2.1 edit) — revisit only if the white notch bites users.
- **Live cloud pricing.** Google publishes no pricing API; only scraping the pricing page could beat
  the build-time table, and it would break silently. Estimates are labelled as such.
- **Automated aesthetic scoring beyond sharpness.** Needs a heavy scoring model; the cheap Laplacian
  check covers the common "is it blurry" case without a new dependency.
- **Regularization-image generation.** Niche for single-character LoRAs on these trainers.
- **`platformdirs` cache relocation.** The repo-local `.cache/` is consistent with how the app
  resolves `.env`/models and is self-contained; not worth the churn.

## GitHub About / topics

Kept in sync with the code so the repo blurb is accurate. Current copy (refreshed for 0.24.0):

- *Description:* "Turn a character, style, or concept into a ready-to-train LoRA dataset -
  consistent multi-angle shots with a face-likeness check, smart captions (prose / Danbooru /
  e621 / taggers), and configs for ai-toolkit, kohya, musubi, OneTrainer and Fizgig. Local or
  cloud, per stage. No training launched, no telemetry."
- *Topics:* lora, lora-training, dataset-generation, stable-diffusion, flux, sdxl, pony-diffusion,
  image-captioning, wd-tagger, sam3, comfyui, qwen-image, ai-toolkit, kohya, gradio, huggingface,
  generative-ai, onetrainer, musubi-tuner, krea (GitHub's limit is 20).

## Security posture

- UI binds to `127.0.0.1`; no auth layer, so it must not be exposed (`share=True` is deliberately
  not used). `_allowed_media_paths()` widens Gradio's `allowed_paths` to the drive roots (`/` on
  POSIX, each present drive on Windows) so galleries can preview images in **any** user-entered
  input/output folder — the app is designed to point any tab at any folder, and `allowed_paths` is
  fixed at launch, so it cannot be narrowed per-request as the user types new paths. The tradeoff,
  stated plainly: **while the app runs, the localhost file endpoint can serve any file the process
  can read** (`http://127.0.0.1:7861/file=…`). That is acceptable *only* because the bind is
  localhost-with-no-auth — the same trust boundary the whole app already assumes. Mitigation is
  operational, not code: keep the bind on `127.0.0.1`, never add `share=True`, and don't forward or
  expose the port. (Considered and rejected: narrowing to the configured roots or to `$HOME` — both
  break the standalone "preview images from any folder" workflow for datasets stored elsewhere, for
  a read surface that the localhost boundary already contains.)
- **Launch hardening (0.21.0), all in `app.LAUNCH_KWARGS` and pinned by
  `tests/test_launch_security.py`:**
  - *DNS rebinding.* Gradio's CORS check only runs when the `Host` header is a localhost name,
    so a web page whose domain re-resolves to `127.0.0.1` could read any file the endpoint
    serves (including `.env`). A Starlette `TrustedHostMiddleware` (passed through
    `app_kwargs`) answers 400 to any `Host` other than `127.0.0.1`/`localhost`.
  - *`.env` is in `blocked_paths`,* which beats `allowed_paths`, so the keys file is 403 even
    though its drive root is allowed. Before 0.21.0 it was served.
  - *Run history is off* (`run_history=False`). Gradio 6 records every call's inputs and outputs
    in the browser and offers to upload them to a Hugging Face bucket; the app never had it.
- **Pillow decoder allowlist.** `studio/__init__.py` drops every Pillow decoder except PNG, JPEG,
  WebP, BMP and TIFF (the formats `IMAGE_EXTS` accepts). Pillow picks a decoder by content,
  not extension, so without this a renamed EPS/PDF/JPEG2000/... file reaches decoders with open
  CVEs that only Pillow 13 fixes (EPS also runs Ghostscript). Pinned by
  `tests/test_pillow_formats.py`. Since 0.22.1 Python 3.11+ installs Pillow 13 (an environment
  marker in `requirements.txt`); Pillow 13 needs 3.11, so 3.10 stays on 12.3 and the allowlist
  is its mitigation. Kept on 13 too: it still narrows the attack surface.
- **Dependency floors are security floors.** The setup scripts install without `-U`, so a raised
  floor in `requirements.txt` is what moves an existing install off a vulnerable version. Check
  with `pip-audit -r requirements.txt` before each release (and the floors themselves with
  `--no-deps`). Still open (pip-audit clean otherwise as of 0.24.1): Pillow 12.3's CVEs on
  Python 3.10 only (see above), and CVE-2026-137940 in Pillow 13.0.0 (a crash in `ImageMath`,
  which this app never calls; no fixed release yet).
- **Costs and content are the user's responsibility**, stated in-app (header banner + "Costs & your
  responsibility" accordion) and in the README. Cloud calls bill the user's own key; custom
  endpoints bill whatever provider the user points at. No charges flow through this project.
- API keys live in `.env` (gitignored; `setup.sh` chmods it 600) or the environment, and are only
  sent to their own vendor endpoints.
- No telemetry; the only network calls are the ones the selected backends require (plus the
  best-effort, disable-able update check).
- **Publishing to Hugging Face is opt-in, private by default, and outbound.** It runs only on an
  explicit button/`--publish-hf`, creates the dataset private unless the user chooses public, and
  reads the write token only from `HF_TOKEN` (never persisted). It uploads every image in the
  dataset folder to a remote host — the in-app notice states the user is responsible for the rights
  to that content and for HF's terms. Once uploaded, content may be cached/indexed even if later
  deleted. A publish and the export zip hold the same files, `package.shared_files`: top-level
  images, captions, `metadata.jsonl` and readmes. Everything else stays: `metadata.json`, the
  Train tab's configs and `validation/` hold absolute local paths (the user's account name and
  folder layout). Until 0.24.1 this was a list of what to leave out, and each new local file
  (`onetrainer.json`, `.caption-backup/`) leaked until someone added it. Keep it an allowlist.
  PNG text chunks are cut from the shared copy: a ComfyUI shot carries its whole graph there
  (prompt, reference file name, model names) and Preprocess's PNGs the `dd_source` chunk (source
  file name, size, capture time). The local dataset keeps them; ⑤ reads `dd_source`.
  Images exported verbatim keep their own EXIF (a JPEG straight from a phone can carry GPS).
  Since 0.23.1 export and publish name the GPS-tagged files (a warning, not a block); see Future ideas.
  `publish_dataset`'s `[warning]` lines (GPS, an already-public repo) are kept in the UI result,
  not only flashed on the progress bar.
- Local model weights come from Hugging Face as safetensors; the WD/Z3D taggers download an ONNX
  model + tag CSV from a public repo (no gating). `onnxruntime` is an optional, lazy dep.
- The ⑤ Train tab **generates and displays** config files and a run command — it never executes a
  subprocess or shell, so there is no command-injection surface. Generated configs reference the
  user's own model ids/paths; no credentials are embedded.
- `.cache/user_settings.json` (gitignored) stores filesystem paths + hyperparameters only.
</content>
