---
library_name: paddlepaddle
language:
- km
- en
pipeline_tag: image-to-text
tags:
- ocr
- handwriting
- khmer
---
# PP-OCRv5 Mobile Khmer — Stage 10
Fine-tuned PP-OCRv5 mobile recognizer with hybrid CTC decoding. Input: a cropped handwritten line, not a page. The release must include the complete `Stage10_best_model.zip` containing the visual weights, architecture, dictionary, pooling patch, forward/reverse 5-gram models, word prior, GRU models and decoder configuration. Use the associated project repository's `demo/khmer_line_demo.ipynb` or `notebooks/12_final_evaluation_cpu.ipynb` (not the standard PaddleOCR inference API). KHCWER macro-average results (commit 17e44f0, KhmerCut 0.2.0): validation 194 lines, 8.22% CER / 24.01% WER; official test 217 lines, 9.56% CER / 26.48% WER. Test Khmer n=215: 9.58% / 26.55%; mixed n=2: 7.32% / 18.75%; Latin n=0: N/A. Earlier development protocol (NFC and ICU) gave validation 8.63% / 31.92%, test 9.92% / 40.36%; these are different metrics on the same predictions, not a new training gain. Confirm common macro averaging across team models. Trained on the authorized project dataset with statistical and neural priors fitted on training transcriptions only. Limitations: difficult handwriting, segmentation sensitivity, small held-out split; not suitable for unsupervised high-stakes transcription. Review redistribution rights for the training corpus, weights and learned language priors before making this repository public. No license is asserted here pending owner approval. Project source repository (private; access required): [Khmer_HandWritten_OCR](https://github.com/PunleuTY/Khmer_HandWritten_OCR). The PP-OCRv5 contribution is intended for `models/ppocrv5/` after team review. The checkpoint archive preserves the original selection metadata and historical development notes; the KHCWER scores on this card are the final rescored results.
