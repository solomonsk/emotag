# EmoTag
Rare-emotion recognition under domain shift: LoRA vs full fine-tuning, Reddit to app reviews.

## Research question
Does LoRA fine-tuning of DistilBERT recover the performance of full fine-tuning
on GoEmotions, especially on rare emotions? And how do TF-IDF baselines, full
fine-tuning and LoRA each degrade when applied to app and product reviews?

Training domain: Reddit comments (GoEmotions, 27 emotions + neutral).
Target domain: app and product reviews (small hand-labelled set).

## Metrics
Primary: macro-F1, macro PR-AUC.
Secondary: rare-label F1, trainable parameters, peak GPU memory, latency.
"Rare" labels = the bottom third of the 27 emotions by training-set count
(list fixed in M2, before any model is trained).


## Success criteria
1. LoRA (rank 8) is within 1.0 point of full fine-tuning on macro PR-AUC,
   averaged over seeds.
2. LoRA's rare-label F1 is not more than 2.0 points below full fine-tuning.
3. Both transformer models beat the best TF-IDF baseline on macro PR-AUC.
4. Under domain shift, the transformers lose less macro-F1 than the
   TF-IDF baseline does.
If confidence intervals overlap, the result is reported as inconclusive,
not as a win.

## Hardware and versions

- Training: Google Colab free tier, Tesla T4 (15 GB), driver 580.82.07, CUDA 13.0
- Colab: Python 3.13.16, torch 2.14.1+cu130, transformers 5.24.0, peft 0.22.0, datasets 4.8.5
- Local (CPU analysis and API): Python 3.10.0; packages pinned in requirements-lock.txt
- Base model: distilbert-base-uncased

## How to reproduce
(fill in at the end)
