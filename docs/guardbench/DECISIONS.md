# Owner decisions

Each row has a **default that is already implemented**. An empty "Chosen" cell means the default stays in force and stays a
`proposal`. To change a row, tell the builder (or edit the cell and the matching value in the config named in the last column).

| # | Decision | Default in force | Chosen | Informed by | Where it lives |
|---|---|---|---|---|---|
| D1 | OCR engine for real runs | none: `stub` (cannot read pixels, every OCR guard reports `ocr blind` on real frames); adapters for Tesseract and PaddleOCR (provisional) are ready | | [`OCR_DECISION.md`](OCR_DECISION.md) (licences with links; accuracy not yet measured: no real engine was installed) | `GUARD_OCR` env, `vlmeval/guardbench/ocr.py` |
| D2 | `ocr_read_floor`: the share of sign texts the OCR must read | 0.8 (proposal) | | S1 warning (b) | `vlmeval/guardbench/configs/limits.yaml` |
| D3 | `min_scored_clusters`: fewer scored test clusters than this and the run is not decision-grade | 10 (proposal) | | S6 | `limits.yaml` |
| D4 | Expected POPE score and tolerance for the public anchor | expected 86.8 from the InternVL3.5 report (Table 6, column "POPE (avg)", row InternVL3.5-1B), tolerance 1.0 F1 point (proposal). The paper gives no metric definition, so it may not equal the pooled F1 that `POPE_rating` computes. Without a row the anchor records a self-reference | | https://arxiv.org/html/2508.18265v2 | `vlmeval/guardbench/configs/anchors.yaml`, `limits.yaml` (`anchor_tolerance_f1_points`) |
| D5 | Must the Hugging Face POPE equal the opencompass POPE before the anchor counts? | no; every anchor report says "equivalence with opencompass POPE not verified" | | not checked (the opencompass file was not compared) | `scripts/guardbench/anchor.py` |
| D6 | Change the yes/no parser for answers like "Yes, there is..."? | no change; the report proposes it with its item count | | the "Unparsed answers" section of each report (needs a real run) | `vlmeval/guardbench/tracks/t1_pope.py:parse_yes_no` |
| D7 | Training data for the probes (S1S, S2S, S2H), with licence review | none; real training is blocked. MEVA and VIRAT are refused as training data | | needs a dataset whose licence allows training | `scripts/guardbench/train_probe.py --licence-reviewed` |
| D8 | Where the VIRAT agreement record lives (`GUARD_VIRAT_AGREEMENT`) | unset, so VIRAT is refused | | https://viratdata.org/resources/VIRAT-Video-Data-Set-Protection-Agreement-1-4-11.pdf; contact `viratdata@public.kitware.com` | `scripts/guardbench/fetch.py` |
| D9 | Which MEVA clips to fetch | the planner's proposal: at least 10 test-split clips, at least 3 cameras, at least 2 days, with vehicles (the current list gives 10 clips, 10 cameras, 7 days, about 1.57 GB) | | `fetch.py plan ... --want-test 10 --want-vehicles` | `scripts/guardbench/fetch.py` |

Also still `proposal` (no owner sign-off): every threshold in `vlmeval/guardbench/configs/thresholds.yaml`, `min_free_gpu_gb`
(4), `unparsed_sample_cap` (50), the sampling stride suggested in the operator guide (30).

**T7 visual sign-off: pending a human.** See [`ROADMAP.md`](ROADMAP.md).
