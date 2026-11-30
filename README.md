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
| Pretrained LM | `HuggingFaceTB/SmolLM2-135M`, fully fine-tuned together with the projector. |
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

> Experiments are in progress. The tables below are generated automatically by `python -m tinycxr.report_tables` from the files in `runs/` and will be filled in when the runs are complete.

**Main results (test split)**

| Model | LM params | BLEU-1 | BLEU-4 | ROUGE-L | METEOR | CE micro-F1 | CE macro-F1 | Abnormal F1 | Distinct |
|---|---|---|---|---|---|---|---|---|---|
| Template | – | | | | | | | | |
| Retrieval (RAD-DINO) | – | | | | | | | | |
| Text-only TinyGPT | ~11M | | | | | | | | |
| TinyGPT + RAD-DINO (scratch) | ~11M | | | | | | | | |
| SmolLM2-135M + RAD-DINO | 135M | | | | | | | | |

**Grounding test**

| Model | CE-F1 real | CE-F1 shuffled | CE-F1 zero |
|---|---|---|---|
| TinyGPT + RAD-DINO | | | |
| SmolLM2-135M + RAD-DINO | | | |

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
tests/              unit tests for text cleaning, tokenizer, metrics, labeler, data loading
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
done

python -m tinycxr.report_tables --runs runs --out results
python -m pytest tests
```

Each run writes `config.json`, `log.csv`, `split.json`, `predictions_{real,shuffled,zero}.csv` and `metrics.json` to `runs/<name>/`.

## Limitations

* IU X-Ray is small and comes from a single institution. Results may not transfer to larger datasets such as MIMIC-CXR, which needs credentialed access and was not used here.
* There is no official split. I use a fixed random report-level split, so numbers are not directly comparable with papers that use other splits.
* The clinical labeler is rule-based and not a radiologist. Its agreement with the human-coded field is reported, and per-finding numbers for rare findings have high variance.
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
