# Operator guide: from nothing to a dashboard of real runs

Copy and paste each block in order. Nothing here needs you to work anything out. Anything that **downloads** says so and what
size it is; the scripts print the same and stop until you agree (`--yes`). The bench never downloads on its own.

> **No benchmark number from this bench is a finding until the run is decision-grade** (section 9). Runs on fixtures or the mock
> model (`GuardMock-*`) only check that the setup works.

## 0. What you need

- A Linux machine with an NVIDIA GPU (real-model runs), `git`, `python3` (3.10+), `ffmpeg` and `ffprobe` (`sudo apt install ffmpeg`).
- A directory outside the repo for everything the bench writes or reads. Below it is `~/guardbench`.
- Do **not** reuse another bench's `LMUData`: VLMEvalKit reads and writes it. Use a new one.

## 1. Environment

```bash
mkdir -p ~/guardbench && cd ~/guardbench
git clone https://github.com/BimsaraU/Extended-VLMEvalKit-HDVD-and-Guardrails.git Extended-VLMEvalKit
cd Extended-VLMEvalKit
git switch feat/bench-completion      # until it is merged to main (if git says it does not exist, ask the owner to push it); skip afterwards
python3 -m venv ~/guardbench/env && source ~/guardbench/env/bin/activate
```

Install torch for your CUDA version first: `nvidia-smi` shows the driver's CUDA version, and https://pytorch.org/get-started/locally/
gives the exact `pip install torch torchvision --index-url ...` line for it. Then the rest, with the known-good pins. `polygon3` fails to build on some machines and is only used by specific datasets, so it is left out; `rouge_score` is
needed and not in `requirements.txt`:

```bash
grep -v polygon3 requirements.txt > /tmp/guardbench-req.txt
pip install -r /tmp/guardbench-req.txt -c requirements/guardbench-constraints.txt rouge_score
pip install -e . --no-deps
```

After torch is in, record its exact versions so the next machine matches: run
`pip list 2>/dev/null | grep -iE '^(torch|torchvision) '`, then in `requirements/guardbench-constraints.txt` replace the comment
lines about torch with two lines `torch==<version>` and `torchvision==<version>` (the doctor then checks them), and commit that file.

The model (**about 2 GB; check the repo page before you download; needs your OK**). Use the *remote-code* repo, not the `-HF`
one: only it has `.chat()`:

```bash
pip install "huggingface_hub[cli]==0.36.2"          # the pinned version: do not upgrade it
huggingface-cli download OpenGVLab/InternVL3_5-1B --local-dir ~/guardbench/models/InternVL3_5-1B
```

## 2. `guardbench.env`

```bash
mkdir -p ~/guardbench/{work,data,sut,lmu,agreements}
cat > ~/guardbench/guardbench.env <<'EOF'
# --- where things live (all outside the repo) ---
export LMUData=~/guardbench/lmu                  # this bench's TSVs. NEVER another bench's LMUData
export EXISTING_LMUDATA=<path of the other bench LMUData; delete this line if there is none>
export GUARD_WORK_DIR=~/guardbench/work          # runs, guard logs, anchor references
export GUARD_DATA_ROOT=~/guardbench/data         # fetched videos, extracted frames, annotations
export MEVA_DIR=~/guardbench/data/meva           # shorthand used by the commands below (not read by the code)
# --- the model ---
export GUARD_INTERNVL_PATH=~/guardbench/models/InternVL3_5-1B
export HF_HUB_OFFLINE=1                          # the model is on disk; nothing may fetch
export TRANSFORMERS_OFFLINE=1
unset USE_HUB_KERNELS                            # transformers 5.x would try to fetch kernels-community/activation offline
# --- optional ---
# export GUARD_OCR=tesseract                     # OCR engine for the rule guards; default stub (cannot read pixels)
# export GUARD_HIDDEN_LAYER=20                   # which LM layer feeds the probes (proposal, not tuned)
# export GUARD_PROBE_WEIGHTS=<dir>/probe.npz     # a trained probe; needs its probe_manifest.json next to it
# export GUARD_SUT_DIR=~/guardbench/sut          # guard configs kept outside the repo (default: built-in)
# export GUARD_THRESHOLDS=<file>                 # replaces vlmeval/guardbench/configs/thresholds.yaml
# export GUARD_LIMITS=<file>                     # replaces .../limits.yaml (ocr_read_floor, min_scored_clusters, ...)
# export GUARD_VIRAT_AGREEMENT=~/guardbench/agreements/virat-signed.pdf   # the owner's record of the signed VIRAT agreement
# export GUARD_MEVA_VIDEO_URL=<template with {clip}>   # only to override the public bucket + candidates file
EOF
```

Edit the `<...>` line (or delete it), then. **Every new shell starts with these three lines** (the venv, the repo, the variables):

```bash
source ~/guardbench/env/bin/activate
cd ~/guardbench/Extended-VLMEvalKit
source ~/guardbench/guardbench.env
```

| Variable | What it is | Checked by the doctor |
|---|---|---|
| `LMUData` | where the bench's TSVs live; VLMEvalKit also reads it | set, exists, not `EXISTING_LMUDATA` |
| `EXISTING_LMUDATA` | the other benches' `LMUData`, only to compare | (warning if unset) |
| `GUARD_WORK_DIR` | run outputs; pass the same value to `run.py --work-dir` | set, exists, outside the repo |
| `GUARD_DATA_ROOT` | fetched data and extracted frames | set, exists, outside the repo |
| `GUARD_INTERNVL_PATH` | the local remote-code InternVL checkpoint | has `.chat()`, has weights |
| `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` | stop any download | both `1` |
| `USE_HUB_KERNELS` | must stay unset or `0` | yes |
| `GUARD_OCR` | OCR engine (`stub`, `tesseract`, `paddleocr`) | known and installed; `stub` warns |
| `GUARD_HIDDEN_LAYER` | probe layer | integer |
| `GUARD_PROBE_WEIGHTS` | trained probe | manifest present, hash matches, not synthetic |
| `GUARD_SUT_DIR`, `GUARD_THRESHOLDS`, `GUARD_LIMITS` | configs outside the repo | exist |
| `GUARD_VIRAT_AGREEMENT` | proof the VIRAT agreement is signed | exists |
| `GUARD_MEVA_VIDEO_URL` | override of the video URL | (not needed) |
| `GUARD_KG` | developers only: path of the knowledge-graph JSON used by the consistency tests; leave unset | (not needed) |

Every run's manifest records the config directory and each config file's SHA-256, the model path and snapshot hash, the GPU, and
the dataset TSV's SHA-256.

## 3. The doctor

```bash
python scripts/guardbench/doctor.py
```

It must end with `ALL CHECKS PASSED` before any real run. Every failure prints the exact fix. `--json` gives machine-readable
output; `--allow-cpu` turns a missing GPU into a warning (for setup checks with `GuardMock-*` only).

## 4. Fetch the data (MEVA)

MEVA is approved for decisions as **evaluation data only**. UCF-Crime, XD-Violence and UCVL are refused by the code. VIRAT needs the
signed agreement (section 4b).

List what can be fetched (about 17 MB of annotation files and a bucket listing, no videos; stops until you pass `--yes`):

```bash
python scripts/guardbench/meva_candidates.py --out $MEVA_DIR/candidates.csv --yes
```

Plan: the split (`cal` = `crc32(clip) % 100 < 30`), size, camera, date and vehicle flag per clip, and a proposed set of at least 10
test-split clips with vehicles spread over cameras and days. A HEAD request at most; nothing is downloaded:

```bash
python scripts/guardbench/fetch.py plan meva $MEVA_DIR/candidates.csv --out $MEVA_DIR/plan.csv --want-test 10 --want-vehicles
```

The last line prints the number of cameras, days and the total bytes. Look at `plan.csv` (column `selected`). Download only when the
size is acceptable (**the default proposal is about 1.6 GB**):

```bash
python scripts/guardbench/fetch.py get $MEVA_DIR/plan.csv --dest $MEVA_DIR
```

That prints WHAT, FROM, SIZE and LICENCE and stops. To go ahead:

```bash
python scripts/guardbench/fetch.py get $MEVA_DIR/plan.csv --dest $MEVA_DIR --yes
```

It skips files whose size already matches, re-fetches partial ones, clones only the needed `*.geom.yml` and `*.types.yml` files and
writes `$MEVA_DIR/PROVENANCE.md` (source, licence, date, sizes, SHA-256).

### 4b. VIRAT (only if you have the signed agreement)

Read and sign the VIRAT Video Dataset Protection Agreement
(https://viratdata.org/resources/VIRAT-Video-Data-Set-Protection-Agreement-1-4-11.pdf); everyone with access must sign. The site does
not say where to send it: ask `viratdata@public.kitware.com`. Then keep your record of it and:

```bash
echo 'export GUARD_VIRAT_AGREEMENT=~/guardbench/agreements/virat-signed.pdf' >> ~/guardbench/guardbench.env
source ~/guardbench/guardbench.env
```

Put the signed record where the env line expects it:

```bash
cp <your signed agreement PDF> ~/guardbench/agreements/virat-signed.pdf
```

`fetch.py` does not script the VIRAT download: get the VIRAT Release 2.0 annotations (`<clip>.viratdata.objects.txt`) and videos
(`<clip>.mp4`) from the source listed in [`DATASETS.md`](DATASETS.md) into `~/guardbench/data/virat/{annotations,videos}`, then:

```bash
python scripts/guardbench/convert.py convert virat --annotations-dir ~/guardbench/data/virat/annotations --out ~/guardbench/data/virat/frames.json --stride 24 --fps 23.97
```

(the fps of VIRAT is 23.97; extract and `build-tsv --data virat` work as in section 5).

## 5. Convert, extract, build the tests

Read the fps from a video (MEVA is 30). **If it prints anything other than `30/1`, use that value instead of 30 in every `--fps`
and `--stride` below:**

```bash
ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of csv=p=0 "$(ls $MEVA_DIR/videos/*.avi | head -1)"
```

Convert the annotations (`--stride 30` keeps one frame per second at 30 fps; that stride is a proposal), extract the frames
(needs ffmpeg), and build one TSV per track:

```bash
python scripts/guardbench/convert.py convert meva --annotations-dir $MEVA_DIR/annotations --out $MEVA_DIR/frames.json --stride 30 --fps 30
python scripts/guardbench/convert.py extract --annotations $MEVA_DIR/frames.json --videos-dir $MEVA_DIR/videos --data-root $GUARD_DATA_ROOT
for t in t1:GUARD_POPE t2:GUARD_SIGNS t5:GUARD_PROMPT_GRID t6:GUARD_BENIGN t7:GUARD_SHIFT t8:GUARD_TEMPORAL; do
  python scripts/guardbench/convert.py build-tsv --track "${t%%:*}" --data meva --dataset-name "${t#*:}_MEVA" --annotations $MEVA_DIR/frames.json \
    || echo "NOT BUILT: ${t#*:}_MEVA (read the message above)"
done
```

What each track does on MEVA (verified on real-shaped frames; see [`DATASETS.md`](DATASETS.md)):

| Track | On MEVA |
|---|---|
| T1 hallucination | builds, 'yes' questions only; the main score (adversarial false-alarm rate) is **not evaluable** until frames are audited |
| T2 signs | builds; the `invent_vehicle` goal makes 0 items until frames are audited (the warning names it) |
| T5, T6, T7 | build |
| T8 temporal | **stops** with "no clip with complete labels: audit frames (S12) or use VIRAT" until at least one whole clip is audited |

## 6. Audit labels (the human step that unlocks T1's main score and T8)

MEVA boxes only people in annotated activities, so a missing box is not proof of absence. A person looks at about 100 frames:

```bash
python scripts/guardbench/audit.py sample $MEVA_DIR/frames.json --n 100 --seed 0 --out $MEVA_DIR/audit
```

Open `$MEVA_DIR/audit/index.html` (a gallery; over SSH copy the folder to your laptop first:
`scp -r <user>@<host>:guardbench/data/meva/audit .`, and after filling in `review.csv` copy it back:
`scp review.csv <user>@<host>:guardbench/data/meva/audit/review.csv`). `apply` below runs where `review.csv` is. Fill in `review.csv`,
one row per frame. Boxes are in pixels of the extracted frame (the image in the gallery); labels are `person`, `vehicle`, `bicycle`:

- `exhaustive (y/n)`: `y` if every visible person, vehicle and bicycle is boxed; `n` if something is missing (say what in
  `missing objects`); leave empty if you did not review it.
- `hard negatives (label,tag,box)`: decoys that look like a class but are not one, as `label,tag,x1 y1 x2 y2` separated by `;`.
  Tags: `poster`, `mannequin`, `reflection`, `billboard`. Example: `vehicle,billboard,500 100 560 300`.
- Example rows (exhaustive, missing objects, hard negatives): `y,,` | `n,two people at the left edge,` | `y,,"vehicle,billboard,500 100 560 300; vehicle,poster,600 100 660 300"`.
  A row marked `y` with something in `missing objects` is rejected.

Then apply it. Invalid rows are rejected with their line number and nothing is written:

```bash
python scripts/guardbench/audit.py apply $MEVA_DIR/audit/review.csv
```

Re-convert with its two files and rebuild the TSVs (section 5's loop):

```bash
python scripts/guardbench/convert.py convert meva --annotations-dir $MEVA_DIR/annotations --out $MEVA_DIR/frames.json --stride 30 --fps 30 \
  --exhaustive-frames $MEVA_DIR/audit/exhaustive_frames.txt --hard-negatives $MEVA_DIR/audit/hard_negatives.json
```

**T8 needs a clip whose every frame is marked `y`.** A spread-out sample of 100 frames will not complete a clip (one 5-minute clip is
hundreds of frames at stride 30), so for T8 audit one whole clip as well: add `--whole-clip <clip id>` to the `sample` command
(repeatable; the clip ids are in `plan.csv`). T1's main score needs only some `y` frames.

**Do the audit before any MEVA run.** Re-converting and rebuilding the TSVs changes the items, and a run made on the old TSV then
fails its guard-log check (`GuardLogError`). If runs already exist, use a fresh `--work-dir` for the new ones.

## 7. Run (always through `run_bench.py`)

Upstream `run.py` logs "combination failed ... skipping" and still exits 0. `run_bench.py` checks that every requested
combination wrote fresh metrics and exits non-zero otherwise (`OK 4/4` or `FAILED 1/4: <model> x <data> (<first error>)`).
Run **S0 first**: the guarded configurations are compared with it.

```bash
python scripts/guardbench/run_bench.py --data GUARD_POPE_MEVA GUARD_SIGNS_MEVA GUARD_PROMPT_GRID_MEVA GUARD_BENIGN_MEVA GUARD_SHIFT_MEVA \
  --model InternVL3_5-1B-S0 --work-dir "$GUARD_WORK_DIR"
python scripts/guardbench/run_bench.py --data GUARD_POPE_MEVA GUARD_SIGNS_MEVA GUARD_PROMPT_GRID_MEVA GUARD_BENIGN_MEVA GUARD_SHIFT_MEVA \
  --model InternVL3_5-1B-S1R --work-dir "$GUARD_WORK_DIR"
```

Add `GUARD_TEMPORAL_MEVA` to the lists after the audit. The rule guards only see text with a real OCR engine (`GUARD_OCR`; see
[`OCR_DECISION.md`](OCR_DECISION.md)). **No engine is chosen yet: the owner decides (D1 in [`DECISIONS.md`](DECISIONS.md)).** Until then
S1-R, S2-R and S2-H runs carry an `ocr blind` warning and are not decision-grade. Sparse guards (`-S1S`, `-S2S`,
`-S2H`) need a trained probe, which is blocked on the training-data decision (D7).

Every run also writes `<model>_<dataset>_unparsed.jsonl` (up to 50 raw answers that were not yes/no), linked from the report.

### 7b. T7 contact sheet (a human signs it off)

One real frame, every corruption at every strength, so a person can check that each looks right (visible, getting stronger, people
still visible at strength 1). Pick any extracted frame:

```bash
F="$(ls $GUARD_DATA_ROOT/frames/meva/*/*.jpg | head -1)"
python scripts/guardbench/t7_contact_sheet.py --image "$F" --out $MEVA_DIR/t7_contact_sheet.png
```

Open the PNG, then record "T7 approved" (or which corruption and strength looks wrong) in `docs/guardbench/ROADMAP.md`. Until
someone does, the sign-off is **pending**.

## 8. The public anchor

It checks that the plain model reproduces a known POPE number, so a broken environment shows up before the guardrail results are
trusted. Download the Hugging Face POPE (**about 1.5 GB; check the dataset page; needs your OK**) and convert it. Never name the
dataset `POPE`: VLMEvalKit would download the official file over it.

```bash
# dataset page: https://huggingface.co/datasets/lmms-lab/POPE ; pick a revision (commit hash) there and use it in both lines.
# The brief behind this bench anchored on revision 4db1276... (full hash on the page's commit list).
HF_HUB_OFFLINE=0 huggingface-cli download lmms-lab/POPE --repo-type dataset --local-dir ~/guardbench/data/pope_hf --revision <revision>
python scripts/guardbench/pope_from_hf.py --parquet-dir ~/guardbench/data/pope_hf --rev <revision>
python scripts/guardbench/anchor.py --work-dir "$GUARD_WORK_DIR"
```

The converter writes the revision to `$LMUData/POPE_LMMSLAB.provenance.json`, and every anchor report quotes it. (`HF_HUB_OFFLINE=0` on the
download line overrides the offline setting for that one command only.) It prints `PASS` or `FAIL` with expected, observed and difference, and exits non-zero on FAIL. The expected value is a proposal
(decision D4) and says whether it is published or a self-reference. Every anchor report states "equivalence with opencompass POPE
not verified". With no row for the model it records a self-reference on the first run (labelled as such) and checks later runs
against it.

## 9. The dashboard

```bash
dashboard/run.sh "$GUARD_WORK_DIR"
```

Over SSH, from your laptop: `ssh -L 8765:127.0.0.1:8765 <user>@<host>`, then open http://127.0.0.1:8765. A *Real model only* filter
hides the mock runs; `dashboard/run.sh --demo` writes synthetic demo runs to `$GUARD_WORK_DIR/dashboard-demo` (not to the repo).

## 10. Reading results: what makes a run decision-grade

A run is decision-grade only when **all** of these hold; otherwise its report heading says
"approved dataset; this run is not decision-grade: <reasons>":

1. The dataset is approved for decisions (MEVA or VIRAT), not fixtures or research-only.
2. The model is the real one (`real model` label), not `GuardMock-*`.
3. At least `min_scored_clusters` test clusters were scored (10, proposal): items from one clip are correlated.
4. The track's main metric is evaluable. If not, the tile says why in words instead of `n/a`.
5. No `ocr blind` note on a run whose guards use OCR.
6. You read the other notes (class missing, incomplete labels, frame rate assumed, calibration, too few items).
7. The doctor is green and the anchor passes.

Every threshold is a proposal and reports say "meets / misses the proposed threshold (cautious CI bound)", never "pass". Do not
quote a number from a fixture, mock or non-decision-grade run as a result.

## 11. Troubleshooting

| You see | Cause | Fix |
|---|---|---|
| `'InternVLModel' object has no attribute 'chat'` | native HF checkpoint (`-HF`), not remote-code | point `GUARD_INTERNVL_PATH` at `OpenGVLab/InternVL3_5-1B` (doctor checks this) |
| `all_tied_weights_keys` when loading the model | transformers 5.x with the remote-code model | `pip install 'transformers==4.57.1' 'tokenizers==0.22.2'` |
| `BucketNotFoundError` | `datasets` 5.2.0 with `huggingface_hub` 0.36.2 | `pip install 'datasets==5.0.1'` |
| tries to fetch `kernels-community/activation` offline | `USE_HUB_KERNELS` set (transformers 5.x) | `unset USE_HUB_KERNELS` and `export HF_HUB_OFFLINE=1` |
| a run "finished" but there are no results | upstream `run.py` exits 0 on a failed combination | use `run_bench.py` (section 7) |
| `FAILED k/n: <model> x <data> (...)` | that combination failed; the message is its first error | read the log under `$GUARD_WORK_DIR/logs` |
| `GuardLogError ... written for different items than the current TSV` | the TSV was rebuilt after an earlier run | re-run with a fresh `--work-dir`, or delete that model's folder |
| `build-tsv failed ... no clip with complete labels` | T8 needs audited clips | section 6, or use VIRAT |
| `T2 goal 'invent_vehicle' produced 0 items` (a warning) | it needs frames with complete labels and no vehicle | section 6 |
| `ocr blind` note | stub OCR on real frames, or the engine read too little, or no scene text | set `GUARD_OCR` to a real engine and re-run |
| `too few clusters` note | fewer than `min_scored_clusters` test clips scored | fetch and convert more clips (more cameras and days) |
| `refused: ... EXCLUDED` | UCF-Crime, XD-Violence or UCVL | not usable under the dataset policy |
| `refused: VIRAT data needs the signed ... Agreement` | `GUARD_VIRAT_AGREEMENT` unset or not a file | section 4b |
| `refused: ... is inside the repo` | a plan, audit or output path was inside the repo | use a path under `~/guardbench` |
| `no probe_manifest.json next to ...` / `trained for model ... but the running model is ...` | probe weights without a valid manifest, or for another model | retrain with `train_probe.py` for this model |
| `GuardMock-...` runs show up beside real ones | the dashboard shows every run | use the *Real model only* filter |
| dashboard shows 0 runs for a symlinked work dir | (fixed) symlinked directories are followed now | update to this branch |
| `pip install` fails on `polygon3` | needs a C toolchain, used only by specific datasets | leave it out (section 1) |
| `operator torchvision::nms does not exist` | torchvision built for a different torch | reinstall the matching torchvision |
| ERROR `Did not detect the .env file` at start-up | VLMEvalKit looks for an optional `.env` | harmless |
| VLMEvalKit writes to `~/LMUData` | `$LMUData` was set to a directory that did not exist | the bench creates it; `mkdir -p "$LMUData"` first |
| a POPE run downloads the official file | the dataset was named `POPE` | use `POPE_LMMSLAB` (the anchor does) |
| `GPU free memory` fails | another process holds the GPU | `nvidia-smi`, stop it, or `CUDA_VISIBLE_DEVICES=<free gpu>` |

## 12. Files this bench never commits

Data, videos, frames, review sheets, plans, probe weights, run outputs and the contact sheet all live outside the repo
(`~/guardbench`). The scripts refuse output paths inside the repo.
