# Reliable Financial NER under Domain Shift

This repository has the code for *Reliable Financial Named Entity Recognition under Domain Shift: Confidence Estimation and Selective Prediction* (MCAIT 2026). Zihao Zheng, Baichuan Li, Junyi Yao, Jiayu Long. [arXiv:2608.19558](https://arxiv.org/abs/2608.19558)


[![Model](https://img.shields.io/badge/%F0%9F%A4%97-model-yellow)](https://huggingface.co/youkijiudai/financial-ner-bert-base-cased)


A financial entity extractor is trained on SEC filings and deployed on financial news and tweets. Which of its predictions are still safe to automate? This code compares confidence signals for a fine-tuned encoder (`bert-base-cased`) and a LoRA-tuned generative model (`Qwen2.5-0.5B-Instruct`): sequence probability, entity-span probability, temperature scaling, and self-consistency. It evaluates them with calibration, AURC, and selective precision across three domains:

| Tier | Dataset | Source |
| --- | --- | --- |
| In-domain (train) | FIN, SEC filings | [`tner/fin`](https://huggingface.co/datasets/tner/fin) (Salinas Alvarado et al., 2015) |
| Near shift | FiNER-ORD, financial news | [`gtfintechlab/finer-ord`](https://huggingface.co/datasets/gtfintechlab/finer-ord) (Shah et al., 2023) |
| Far shift | TweetNER7, tweets | [`tner/tweetner7`](https://huggingface.co/datasets/tner/tweetner7) (Ushio et al., 2022) |

All three are mapped to PER / ORG / LOC.

## Start offline

Run `python audit.py` with Python 3.10+ from the repository root.
It reads the published aggregate metrics in results/paper, matches test domains
by model and seed, and reports mean F1 and paired changes in percentage points.
Use `python audit.py --json` for machine-readable output or pass another
metrics_summary.csv as a positional argument. Each group needs all three domains.
The single generative run is descriptive. Avoid comparing its variability to
the three encoder runs. For routing individual predictions see
[CalibRoute](https://github.com/Garyouki/calibroute/tree/main/examples/financial_ner).

## Pipeline

| Stage | Script | Needs |
| --- | --- | --- |
| 01 | `scripts/01_download_data.py`: fetch the raw sources from the HF Hub | `pyyaml` |
| 02 | `scripts/02_preprocess.py`: harmonize labels, drop MISC / out-of-schema sentences, cap OOD tests at 300 (seed 1234) | `pyyaml` |
| 03–04 | Train and evaluate the encoder (3 seeds), including temperature scaling | `torch`, `transformers` |
| 05–06 | LoRA-tune and evaluate the generative model, including self-consistency (k=5) | `torch`, `transformers`, `peft` |
| 07 | `scripts/07_analysis.py`: metrics, LaTeX tables, figures into `outputs/` | `pandas`, `scikit-learn`, `matplotlib` |

All settings are in [`configs/config.yaml`](configs/config.yaml). Every stage writes a provenance manifest next to its outputs.

## Optional model workflow

The training stack below records the original environment. Prediction downloads
require access to the Hugging Face dataset, whose public availability is unverified.
If unavailable, omit the predictions step and run both training targets after data
preparation. The offline audit works without these dependencies.

```bash
git clone https://github.com/Garyouki/financial-ner-shift && cd financial-ner-shift
pip install -r requirements.txt

make data          # stages 01-02; check the resulting split statistics against results/paper
make predictions   # download the saved predictions from the HF Hub into results/
make analysis      # stage 07: metrics, tables and figures
```

To retrain from scratch, run `make encoder generative analysis`. The scripts pick the device automatically: CUDA first, then Apple MPS, then CPU. To override, set `FNER_DEVICE=cuda|mps|cpu`. `FNER_HALF_DTYPE=bfloat16` switches mixed precision from the paper's float16 to bf16. Each run's manifest records the device and GPU it used. CUDA and MPS give close but not bit-identical results for the same seed. The original runs used an Apple M1 Pro (MPS), about 53 minutes per encoder seed. The fine-tuned encoder weights for all three seeds are on the Hub at [`youkijiudai/financial-ner-bert-base-cased`](https://huggingface.co/youkijiudai/financial-ner-bert-base-cased).

## What this release covers

- **Data:** rebuilt from the upstream sources. CI checks the rebuild against the paper's split statistics. No source text is redistributed here.
- **Encoder:** code, 3-seed predictions and released weights. This fully covers the encoder baseline.
- **Generative model:** code and the saved predictions for seed 42. The predictions and LoRA weights for seeds 13 and 2026, and the Qwen-1.5B scale check reported in the final paper, were not preserved. The 3-seed mean ± std in the paper's generative tables therefore needs those seeds retrained with `make generative`.
- **Paper metrics:** the CSVs produced by the original run are in [`results/paper/`](results/paper/).

### Known issue: ties in rankings

Many sentences have confidence exactly 1.0. Risk–coverage (AURC) and selective-precision curves therefore depend on how ties are ordered. The original run used numpy/pandas' default unstable sort. This release uses a stable sort so results are deterministic. Recomputing from the saved predictions reproduces F1 and selective F1 exactly, and ECE and AUROC to within 0.001. Tie-sensitive AURC and selective-precision values can differ from `results/paper/` by a few points.

## Citation

```bibtex
@misc{zheng2026reliablefinancialnamedentity,
  title         = {Reliable Financial Named Entity Recognition under Domain Shift},
  author        = {Zihao Zheng and Baichuan Li and Junyi Yao and Jiayu Long},
  year          = {2026},
  eprint        = {2608.19558},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2608.19558}
}
```

## License

The code is MIT. The datasets keep their own licenses: FIN is MIT, FiNER-ORD is CC BY-NC 4.0, and TweetNER7 follows its own terms.
