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
Changes : macro metrics are averaged over the
27 emotions. Neutral is trained as the 28th output and reported separately.
All success criteria below use the 27-emotion macro.

## Data
- Source: GoEmotions ("simplified" version), Reddit comments, via Hugging Face
  (google-research-datasets/go_emotions). 27 emotions + neutral = 28 labels.
- Splits: train 43,410 / validation 5,426 / test 5,427. Sizes match the
  dataset card.
- Integrity checks (train): missing texts 0, empty texts 0,
  comments with no label 0, label ids range 0 to 27.
- Labels per comment (train): 1 label: 36,308; 2: 6,541; 3: 532; 4: 28; 5: 1.
  Total 51,103 label assignments, so about 84% of comments are single-label.
- Duplicates: 183 duplicated texts inside train. 32 distinct texts (37 test
  rows, 0.7% of test) also appear in train; these are short generic comments
  such as "Thank you." The official test set is kept unchanged. Only exact
  matches were checked, not near-duplicates.
- The comments are short with median 12 words, 95% are under 25 words, with max 33 words.

### Class imbalance
- Most common: neutral (14,219), then admiration (4,130) among emotions.
- Rarest: grief (77), pride (111), relief (153), nervousness (164).
- Rare labels (bottom 9 of the 27 emotions by training count), saved in
  results/rare_labels.json: grief, pride, relief, nervousness, embarrassment,
  remorse, fear, desire, disgust (counts 77 to 793). The next label,
  excitement (853), is just above the cut.
- Per-label counts: results/label_counts.csv.

### Neutral label rule
Neutral appears in 14,219 training comments. In 1,396 of them (9.8%) it co-occurs with another emotion, so it mostly behaves like 'no emotion' but isn't exclusive, which likely reflects annotator disagreement and label noise. I keep neutral as the 28th label and train all 28 outputs. Macro metrics are averaged over the 27 emotions, and neutral's score is reported separately.

## Plots

### Label frequency
![Label frequency](results/plots/label_frequency.png)
Heavily imbalanced: neutral has 14,219 comments and admiration 4,130, while
grief has only 77, about 54 times fewer than admiration.

### Text length
![Text length](results/plots/text_length.png)
Comments are short: median 12 words, 95% under 25, max 33. Few have fewer
than 3 words, so max_length 64 comfortably covers them.

### Label co-occurrence (27 emotions)
![Co-occurrence](results/plots/cooccurrence.png)
(Gratitude and admiration are the two most overlapped pair of emotions. The comments like "Thank you, you are great" carry both the emotions. Anger with annoyance is the second most overlapped pair.)

### Label co-occurrence with neutral
![Co-occurrence with neutral](results/plots/cooccurrence_with_neutral.png)
(Neutral overlaps mostly with approval.)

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
