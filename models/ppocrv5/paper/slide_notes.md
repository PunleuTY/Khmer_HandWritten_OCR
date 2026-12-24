# Suggested individual presentation (about 2–3 minutes of the 15-minute group talk)

## Slide 1 — Model and training

- PP-OCRv5 Mobile: PPLCNetV3 + SVTR + CTC; auxiliary NRTR during training.
- 48×1536 input, 1.5× horizontal stretching, 183 transcription symbols + CTC blank.
- Train 12,613 nonblank lines; adapt on 1,606 CADT lines. Final decoder: 5-gram forward/reverse, word prior, GRUs.

## Slide 2 — Results and ablations

- Initial fine-tuned validation: 25.71% CER / 88.28% ICU WER.
- Historical ICU final validation: 8.63% / 31.92%. KHCWER validation: 8.22% / 24.01%; official test (217 lines): 9.56% / 26.48%.
- Language-aware decoding gave the largest post-adaptation gain. Tested TTA and checkpoint fusion did not improve the protected pair of metrics.
- KHCWER Khmer 9.58% CER (215), mixed 7.32% (2), Latin N/A (0).

## Slide 3 — Errors and limitations

- Historical ICU: 709 character edits; 609 word edits; a small typo can change Khmer word segmentation.
- KHCWER test WER 26.48%; repeated validation selection, limited mixed data.
- Live demo: upload a single line image; show the recognized text, including any error. Future work: improve visual features and data diversity.

Use the team slide template and replace the shared comparison slide with actual results from all five members and the zero-shot baseline. Do not compare our validation to another model's test results. Export the combined group deck as PDF.
