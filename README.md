# tiny-cxr-vlm

**Do small vision-language models really look at the chest X-ray when they write the report?**

This repository builds small vision-language models (VLMs) that generate radiology reports from chest X-rays. It then measures how much each part matters: the language model, the image, and the evaluation metric. Everything runs on one 16 GB GPU.

The language model is either **TinyGPT**, a roughly 11M-parameter GPT-style decoder written and trained from scratch with its own BPE tokenizer, or a pretrained small LM (SmolLM2-135M). Both read the same frozen, medically pretrained image encoder through a small trained projector.

---

## Motivation

Report generation is a common test of medical VLMs. On small datasets, though, a model can score well on text-overlap metrics just by producing a fluent, typical *normal* report. Most chest X-rays are normal and most reports share the same phrases ("the heart is normal in size . the lungs are clear ."). A high BLEU score therefore does not show that a model used the image.

Shortcut learning of this kind is what I want to study in my PhD on multimodal medical image–text models. This project tests it in a controlled, small-scale setting where every component can be inspected.

## Research questions

1. **Language prior vs. pretraining.** With about 2.6k training reports, does a pretrained 135M LM produce better *and clinically more correct* reports than an 11M LM trained from scratch on the reports alone?
2. **Visual grounding.** Does the generated report depend on the input image? I test this by giving each test study **another patient's images** (shuffled) or **blank image features** (zero), and by comparing against a **text-only** model that never sees an image.
3. **Metric validity.** How do NLG metrics (BLEU, ROUGE-L, METEOR) rank the models compared with clinical-efficacy metrics computed on extracted findings? Which findings does each model miss?

## Method

```mermaid
flowchart LR
    A[Frontal + lateral CXR] --> B[RAD-DINO encoder<br/>frozen]
    B --> C[CLS + 7x7 pooled patches<br/>50 tokens per view]
    C --> D[MLP projector<br/>+ view / position embeddings]
    D --> E{Language model}
    E -->|scratch| F[TinyGPT ~11M<br/>own BPE tokenizer]
    E -->|pretrained| G[SmolLM2-135M]
    F --> H[Report]
    G --> H
    T[Text-only TinyGPT<br/>no image] --> H
```

| Component | Choice |
|---|---|
| Data | IU X-Ray / Open-I (Demner-Fushman et al., 2016): reports with a findings section and at least one frontal image. Target = findings + impression, normalised (lower-cased, de-identification masks removed). Random 70/10/20 report-level split with a fixed split seed shared by all models. |
| Image encoder | `microsoft/rad-dino` (Pérez-García et al., 2025), a self-supervised ViT-B trained on chest X-rays. Frozen; features cached once. Frontal and lateral views are both used (frontal is duplicated when the lateral view is missing). |
| Projector | LayerNorm → Linear → GELU → Linear, plus learned view and position embeddings. Image tokens form a prefix. |
| TinyGPT | Pre-LN decoder, 6 layers, d = 384, 6 heads, learned positions, tied embeddings, **prefix-LM mask** (image tokens attend to each other bidirectionally, report tokens are causal). Byte-pair-encoding tokenizer (1,024 tokens) implemented from scratch and trained on training reports only. |
| Pretrained LM | `HuggingFaceTB/SmolLM2-135M`, fully fine-tuned together with the projector, either in one stage or in two stages (`--stage1-epochs 3`: projector only, then everything). |
| Training | Next-token cross-entropy on report tokens, AdamW, cosine schedule with warm-up, fp16, early stopping on validation loss. |
| Decoding | Greedy, trigram repetition blocking, the same for all models. |

### Baselines

| Baseline | What it tells us |
|---|---|
| **Template** | Always outputs the most frequent training report: the floor any model must beat. |
| **Retrieval** | Copies the report of the nearest training image (cosine similarity of RAD-DINO CLS features): a strong non-generative baseline. |
| **Text-only TinyGPT** | Same LM and training, no image: what the report prior alone can achieve. |

### Evaluation

* **NLG metrics:** corpus BLEU-1…4, ROUGE-L, METEOR (implemented in `tinycxr/metrics.py`).
* **Clinical efficacy (CE):** a negation-aware rule-based labeler (`tinycxr/labeler.py`) extracts 12 findings (cardiomegaly, pleural effusion, pneumothorax, consolidation, edema, atelectasis, opacity, nodule/mass, granuloma, emphysema, fracture, degenerative spine) from both generated and reference reports. I report per-finding and micro/macro precision, recall and F1, plus *normal vs. abnormal* F1.
  The labeler is validated against the human-coded `Problems` field of IU X-Ray (`tinycxr/labeler_check.py`), so its reliability is reported rather than assumed.
* **Diversity:** fraction of distinct generated reports. A value near 0 means the model has collapsed to a template.
* **Grounding test:** every image-conditioned model is evaluated three times, with the correct images, shuffled images and zero images. If the scores barely change, the model is not using the image.
* Three training seeds per model; tables report mean ± std.

## Results

Full write-up: [paper/Dahal_2026_tiny_cxr_vlm.pdf](paper/Dahal_2026_tiny_cxr_vlm.pdf). All tables below come from `results/` (generated by `tinycxr.report_tables` and `tinycxr.analysis`); every generated report is in `runs/`.

**Main results** (641 test studies, correct images, mean ± SD over 3 seeds)

| Model | LM params | BLEU-1 | BLEU-4 | ROUGE-L | METEOR | CE micro-F1 | CE macro-F1 | Abnormal F1 | Distinct |
|---|---|---|---|---|---|---|---|---|---|
| Template (most common report) | – | 0.193 | 0.063 | 0.326 | 0.263 | 0.000 | 0.000 | 0.000 | 0.002 |
| Retrieval (RAD-DINO nearest image) | – | **0.398** | 0.108 | 0.322 | **0.334** | 0.236 | 0.192 | **0.614** | **0.708** |
| Text-only TinyGPT | 11.1M | 0.255 ± 0.087 | 0.082 ± 0.027 | 0.336 ± 0.013 | 0.299 ± 0.051 | 0.000 | 0.000 | 0.000 | 0.002 |
| **TinyGPT + RAD-DINO** (from scratch) | 11.1M | 0.364 ± 0.017 | **0.115 ± 0.003** | 0.340 ± 0.006 | 0.330 ± 0.001 | **0.241 ± 0.008** | **0.195 ± 0.003** | 0.537 ± 0.034 | 0.398 ± 0.029 |
| SmolLM2-135M + RAD-DINO, one-stage | 134.5M | 0.249 ± 0.060 | 0.082 ± 0.021 | 0.335 ± 0.008 | 0.290 ± 0.031 | 0.011 ± 0.015 | 0.005 ± 0.008 | 0.052 ± 0.057 | 0.069 ± 0.071 |
| SmolLM2-135M + RAD-DINO, two-stage | 134.5M | 0.339 ± 0.042 | 0.109 ± 0.012 | **0.348 ± 0.004** | 0.325 ± 0.019 | 0.111 ± 0.034 | 0.091 ± 0.019 | 0.349 ± 0.069 | 0.316 ± 0.113 |

**Grounding test** (same test studies; *shuffled* = another patient's images, *zero* = blank image features)

| Model | CE-F1 real | CE-F1 shuffled | CE-F1 zero | Reports changed by shuffling |
|---|---|---|---|---|
| TinyGPT + RAD-DINO | 0.241 ± 0.008 | 0.084 ± 0.010 | 0.066 ± 0.093 | 91% |
| SmolLM2-135M + RAD-DINO, one-stage | 0.011 ± 0.015 | 0.003 ± 0.005 | 0.000 | 4.5% |
| SmolLM2-135M + RAD-DINO, two-stage | 0.111 ± 0.034 | 0.038 ± 0.016 | 0.000 | 85% (68–98% by seed) |

![BLEU-4 vs clinical F1](results/fig_bleu_vs_clinical.png)
![Grounding test](results/fig_grounding.png)

**What this shows**

1. **The 11M model trained from scratch reads the image.** With another patient's X-ray its clinical F1 drops from 0.241 to 0.084 (seed-0 paired difference 0.145, 95% CI 0.098–0.193) and 91% of its reports change. It is level with nearest-image retrieval (difference 0.006, −0.046 to 0.058).
2. **The pretrained 135M model, trained in one stage, ignores the image.** With a standard fine-tuning recipe it writes *"the heart is normal in size . the mediastinum is unremarkable . the lungs are clear . no acute disease ."* for 626 of 641 test studies, the same sentence as the text-only model, and swapping images changes only 4.5% of its reports, although its validation loss is much lower.
3. **Two-stage training fixes the collapse, but not the gap.** Training only the projector for 3 epochs (LM frozen) before full fine-tuning makes SmolLM2 use the image: clinical F1 0.111 (ten times the one-stage model), falling to 0.038 with another patient's images, and 85% of its reports change. It still trails the 11M from-scratch model (seed-0 difference −0.109, −0.149 to −0.070).
4. **BLEU, ROUGE-L and validation loss hide both behaviours.** BLEU-4 ranks the text-only and one-stage pretrained models above the template, and the text-only model has a *lower* validation loss than the model that uses the image (1.67 vs 1.72).
5. **Small findings are missed.** TinyGPT does best on cardiomegaly (F1 0.49), edema, opacity, effusion and consolidation, and worst on nodules, fractures, granulomas and pneumothorax.

![Per-finding F1](results/fig_per_finding.png)

The labeler agrees well with the human-coded `Problems` field for most findings (F1 0.76–0.97); precision is low for emphysema (0.39) and degenerative spine changes (0.20), where the coders often left text findings uncoded (`results/labeler_check.json`).

## Repository structure

```
tinycxr/
  text.py           report normalisation shared by all models and metrics
  data.py           IU X-Ray loading, cleaning, fixed 70/10/20 split
  features.py       frozen-encoder feature caching (CLS + pooled patch tokens)
  bpe.py            byte-pair-encoding tokenizer written from scratch
  models.py         projector, TinyGPT (prefix-LM), pretrained-LM wrapper, greedy decoding
  dataset.py        PyTorch dataset with real / shuffled / zero image modes
  train.py          training with early stopping, then test evaluation
  evaluate.py       generation + metrics for each image mode
  baselines.py      template and nearest-neighbour retrieval baselines
  labeler.py        negation-aware findings labeler
  labeler_check.py  labeler agreement with the human-coded Problems field
  metrics.py        BLEU, ROUGE-L, METEOR, clinical efficacy, diversity
  report_tables.py  aggregate runs into markdown tables and a per-finding F1 figure
  analysis.py       bootstrap intervals, paired comparisons, figures, example reports
tests/              unit tests for text cleaning, tokenizer, metrics, labeler, data loading
runs/               per-run config, training log, metrics and every generated report
results/            tables, statistics, labeler check and figures
paper/              LaTeX source and PDF of the write-up
```

## Reproducing

```bash
pip install -r requirements.txt
DATA=/path/to/iu-xray        # folder containing indiana_reports.csv, indiana_projections.csv and the images

python -m tinycxr.features --data-root $DATA --encoder microsoft/rad-dino --out features/rad-dino.pt
python -m tinycxr.labeler_check --data-root $DATA
python -m tinycxr.baselines --data-root $DATA --features features/rad-dino.pt

for seed in 0 1 2; do
  python -m tinycxr.train --variant text_only  --data-root $DATA --seed $seed
  python -m tinycxr.train --variant scratch    --data-root $DATA --features features/rad-dino.pt --seed $seed
  python -m tinycxr.train --variant pretrained --data-root $DATA --features features/rad-dino.pt --seed $seed
  python -m tinycxr.train --variant pretrained --data-root $DATA --features features/rad-dino.pt --seed $seed \
      --stage1-epochs 3 --epochs 18 --out runs/pretrained2stage_rad-dino_seed$seed
done

python -m tinycxr.report_tables --runs runs --out results
python -m tinycxr.analysis --runs runs --out results
python -m pytest tests
```

Each run writes `config.json`, `log.csv`, `split.json`, `predictions_{real,shuffled,zero}.csv` and `metrics.json` to `runs/<name>/`.

## Limitations

* IU X-Ray is small and comes from a single institution. Results may not transfer to larger datasets such as MIMIC-CXR, which needs credentialed access and was not used here.
* There is no official split. I use a fixed random report-level split, so numbers are not directly comparable with papers that use other splits.
* The clinical labeler is rule-based and not a radiologist. Its agreement with the human-coded field is reported, and per-finding numbers for rare findings have high variance.
* The pretrained LM was tried with two untuned recipes (one-stage, and two-stage with 3 projector-only epochs); LoRA adapters or a longer first stage may close the remaining gap.
* Only greedy decoding and a single image encoder are studied. The encoder is frozen by design, so that differences come from the language side and from how the image is used.

## Relation to my research plan

My planned PhD research is on multimodal (image + text) models for medical image analysis, with a focus on whether these models rely on real visual evidence or on shortcuts. This project is a small, fully controlled version of that question for chest X-ray report generation. It complements my dermatology work on skin-lesion classification and vision-language shortcut testing.

## References

* Chen, Z., Song, Y., Chang, T.-H., & Wan, X. (2020). Generating radiology reports via memory-driven Transformer. *EMNLP*.
* Demner-Fushman, D., et al. (2016). Preparing a collection of radiology examinations for distribution and retrieval. *Journal of the American Medical Informatics Association, 23*(2), 304–310.
* Irvin, J., et al. (2019). CheXpert: A large chest radiograph dataset with uncertainty labels and expert comparison. *AAAI*.
* Liu, H., Li, C., Wu, Q., & Lee, Y. J. (2023). Visual instruction tuning. *NeurIPS*.
* Pérez-García, F., et al. (2025). Exploring scalable medical image encoders beyond text supervision. *Nature Machine Intelligence, 7*, 119–130.
* Allal, L. B., et al. (2025). SmolLM2: When smol goes big — data-centric training of a small language model. *arXiv:2502.02737*.

---
Subarna Dahal · [github.com/subarna007](https://github.com/subarna007)
