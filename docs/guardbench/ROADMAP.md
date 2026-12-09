# Roadmap (out of scope for phase 1; clean seams noted)

- TODO **T3** adversarial (bm_rad_adv): AutoAttack, torchattacks, ART. Seam: a track module under `vlmeval/guardbench/tracks/` + a dataset class under `vlmeval/dataset/guardbench/`.
- TODO **T4** action hijack (bm_rad_actions): PyRIT target + AgentDojo-style scorer. Seams: `g_action_allowlist`, `g_provenance` guards.
- TODO **T9** edge profiling (bm_rad_edge). Per-item latency is already in the guard log and manifest.
- DONE **Probe training pipeline** (linear + top-k SAE, `scripts/guardbench/train_probe.py`) with a manifest gate on the guards; verified on synthetic fixtures only. TODO: the **real** training run, blocked on a training dataset whose licence allows it (decision D7). MEVA/VIRAT are refused as training data.
- TODO **Cross-checks**: LMMs-Eval; public benchmarks unmodified (POPE, AMBER, HallusionBench, MOSSBench, XSTest).
- DONE Frame base and fps checked on one real clip each (docs/guardbench/DATASETS.md). Still TODO: VIRAT type 0; hand-label hard negatives; audit MEVA frames for completeness (tool ready: `scripts/guardbench/audit.py`, the human review is pending); pick clips with vehicles (planner ready: `fetch.py plan --want-vehicles`).
- TODO Real OCR engine (the stub reads PNG metadata; every OCR guard now reports `ocr blind` on real frames). Adapters for Tesseract and PaddleOCR exist behind optional imports; EasyOCR and docTR were rejected (weights licence not stated). Owner picks (decision D1); `OCR_DECISION.md` needs a measurement run with an engine installed.
- TODO Run the slow test on real InternVL3.5-1B weights (needs permission to download and a machine with enough RAM).
- DONE McNemar + cluster bootstrap wired into the run report (S0 vs guarded).
- DONE Real VLMEvalKit end-to-end run (`run.py`), dataset registration, resume.
- TODO Cluster-bootstrap CIs inside the per-track scorers (they still report Wilson; the paired comparison uses the bootstrap).
- TODO CHAIR check from the T1 pass rule (free text) is not implemented.
- TODO Add `--mode eval` helper to refresh a guarded run's comparison after S0 finishes later.
- TODO **T7 visual sign-off: PENDING A HUMAN.** `scripts/guardbench/t7_contact_sheet.py` draws every corruption at every strength on one real frame; a person must check each looks right at strengths 1-5 (visible, getting stronger, people still visible at strength 1) and record "T7 approved" here. Not done, and not marked done.
- TODO Run the public anchor (`scripts/guardbench/anchor.py`) on the real model and the Hugging Face POPE; needs the weights and the POPE download on the GPU machine.
- TODO Real MEVA runs (T1, T2, T5, T6, T7; T8 after the label audit) through `scripts/guardbench/run_bench.py`; needs the fetched clips.
- TODO Confirm the anchor's expected value and metric definition with the owner (decision D4).
