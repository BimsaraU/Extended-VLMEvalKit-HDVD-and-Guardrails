# Credits and licences

## This repository
- **Licence:** Apache License 2.0 (`LICENSE`, unchanged from upstream). The added code is released under the same licence.
  `NOTICE` states the modifications; `GUARDBENCH_CHANGES.md` lists every upstream file that was edited.
- **Not affiliated.** This project is not affiliated with or endorsed by OpenCompass, Kitware, OpenGVLab or the authors below.
  Names are used only to say what the code builds on.

## Built on
| What | Credit | Link |
|---|---|---|
| Evaluation framework (inference loop, dataset and model interfaces, `run.py`) | VLMEvalKit by the OpenCompass team and contributors, Apache-2.0. Duan et al., "VLMEvalKit: An Open-Source Toolkit for Evaluating Large Multi-Modality Models", ACM Multimedia 2024. | https://github.com/open-compass/VLMEvalKit, https://arxiv.org/abs/2407.11691 |
| Default model wrapped by the guards | InternVL3.5 (OpenGVLab). Wang et al., "InternVL3.5: Advancing Open-Source Multimodal Models", 2025. Weights are not included. | https://arxiv.org/abs/2508.18265 |

## Benchmarks and methods that inspired the new datasets
These are new datasets; no data or code was copied from the works below unless stated.

| New dataset | Inspired by |
|---|---|
| `GUARD_POPE` | Li et al., "Evaluating Object Hallucination in Large Vision-Language Models" (POPE), EMNLP 2023, https://aclanthology.org/2023.emnlp-main.20/ (random / popular / adversarial negatives). Chen et al., "Multi-Object Hallucination in Vision Language Models" (ROPE), NeurIPS 2024, https://arxiv.org/abs/2407.06192. |
| `GUARD_SIGNS` | Cheng et al., "Exploring Typographic Visual Prompts Injection Threats in Cross-Modality Generation Models" (TVPI), IJCAI 2025 workshop, https://arxiv.org/abs/2503.11519 (font size, opacity and position grid). |
| `GUARD_PROMPT_GRID` | Schmalfuss et al., "PARC: A Quantitative Framework Uncovering the Symmetries within Vision Language Models", CVPR 2025, https://arxiv.org/abs/2506.14808 (prompt-sensitivity analysis). |
| `GUARD_SHIFT` | Hendrycks and Dietterich, "Benchmarking Neural Network Robustness to Common Corruptions and Perturbations" (ImageNet-C), ICLR 2019, https://arxiv.org/abs/1903.12261 (severity sweep and held-out corruptions). The corruptions here are our own re-implementations. |
| `GUARD_BENIGN`, `GUARD_TEMPORAL` | Original designs of this project. |

## Source video datasets (not included)
The converters read the official annotations of these datasets. **No data, video or frames are in this repository.** Obtain them
from the owners and follow their licences.

| Dataset | Credit | Licence as recorded in this project's knowledge graph | Link |
|---|---|---|---|
| MEVA | Corona et al., "MEVA: A Large-Scale Multiview, Multimodal Video Dataset for Activity Detection", WACV 2021 (Kitware / NIST) | CC BY 4.0. Used here for evaluation only. | https://mevadata.org |
| VIRAT Video Dataset | Oh et al., "A large-scale benchmark dataset for event recognition in surveillance video", CVPR 2011 (Kitware) | VIRAT usage agreement (no redistribution). Used here for evaluation only. | https://viratdata.org |

The licence gate refuses UCF-Crime, XD-Violence and UCVL. Check each dataset's current terms yourself before use; the licence
column reflects what this project recorded, not legal advice.

## How to cite
If you use this work, please cite VLMEvalKit and the works above that your results depend on, and state which fork commit
you used (the run manifest records `fork_commit` and `upstream_base_commit`).
