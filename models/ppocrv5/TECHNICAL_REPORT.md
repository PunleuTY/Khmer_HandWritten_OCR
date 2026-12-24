# PP-OCRv5 Mobile with hybrid Khmer language decoding

### Method
We fine-tuned the PP-OCRv5 mobile recognition model [1] for cropped handwritten Khmer lines rather than using the full-page OCR pipeline. The dataset contained 12,614 training annotations (12,613 nonempty labels after filtering), 194 validation lines, and 217 test lines. All validation and test lines came from the internal CADT gold dataset. The original training set combined 1,606 internal training lines with 11,008 additional external handwriting lines before filtering. The fixed vocabulary comprised 182 non-space symbols, one space symbol and the CTC blank (184 output classes). The PPLCNetV3 backbone and SVTR sequence encoder were retained, with CTC [2] and an auxiliary NRTR head during training. To preserve the temporal resolution of long lines, we replaced fixed-width adaptive pooling during training with the same local average pooling used at inference. Inputs were resized to height 48, horizontally stretched by 1.5 during adaptation and padded to width 1536. The initial model was trained for 20 epochs (Adam, learning rate 1×10⁻⁴, batch size 4); subsequent target-domain adaptation used 1,606 CADT lines, learning rate 3×10⁻⁵ and batch size 16 with mixed precision. The final visual checkpoint was selected at Stage 2 epoch 4.

To reduce word errors, we used CTC prefix beam search with a forward character 5-gram prior, then reranked its candidates with a reverse 5-gram, a soft word unigram/bigram prior and two GRU language models. The statistical priors used only training transcriptions; the neural models used deduplicated training text with a training-only development split and were trained for eight epochs (48-dimensional embeddings, 96 hidden units). No ground-truth validation or test text was used to fit the language models. The final decoder uses beam size 96, top-k 16, forward LM weight 0.45, Khmer length bonus 1.35, word-prior weight 2.0, reverse LM weight 4.5 and forward/reverse GRU weights 4.0 each. Model selection used validation CER and ICU WER, retaining the prior configuration when the protected metrics regressed. The final Stage 11 checkpoint ensemble did not replace Stage 10.

### Results and evaluation
For model development, we used corpus-level CER and ICU 74.2 WER (Khmer locale) [3]. For cross-model comparison, frozen NFC-normalized predictions and references were rescored using KHCWER [4] (KhmerCut 0.2.0, commit 17e44f0). KHCWER removes whitespace and applies Khmer-specific normalization, then divides each line's character or token edit distance by the longer sequence length. Reported KHCWER scores are arithmetic means across lines (macro averages). The 217 test lines remained held out during model selection.

| Configuration (validation, n=194; historical ICU) | CER (%) | ICU WER (%) |
|---|---:|---:|
| Initial fine-tuned model | 25.71 | 88.28 |
| CADT adaptation (Stage 2) | 14.63 | 74.21 |
| 4-gram shallow fusion (Stage 5) | 10.63 | 46.67 |
| Wider 5-gram beam (Stage 6) | 9.76 | 41.45 |
| Word-aware reranking (Stage 7) | 9.04 | 36.38 |
| Bidirectional 5-gram (Stage 8) | 8.64 | 32.75 |
| GRU hybrid (Stage 10, selected) | 8.63 | 31.92 |

| Official test subset | n | KHCWER CER (%) | KHCWER WER (%) |
|---|---:|---:|---:|
| Khmer | 215 | 9.58 | 26.55 |
| Latin | 0 | N/A | N/A |
| Mixed | 2 | 7.32 | 18.75 |
| Overall | 217 | 9.56 | 26.48 |

KHCWER validation CER/WER were 8.22%/24.01% (194 lines); test CER/WER were 9.56%/26.48% (217 lines). Under the earlier corpus-level ICU protocol, exact line accuracy was 26.73% (58/217). Script categories use reference Khmer Unicode-block characters and ASCII Latin letters. Only two test lines are mixed and none are Latin-only, limiting conclusions.

### Discussion and limitations
Under the earlier ICU validation protocol, horizontal stretching and domain adaptation improved initial recognition. The strongest subsequent gain came from language-aware decoding: Stage 5 reduced validation WER from 74.21% to 46.67%. Wider beams, word-aware and reverse-context reranking improved both metrics; the GRU brought only a small additional reduction. Balanced external replay (Stage 4) improved CER by one edit but worsened WER, and contrast/stretch trials, tested image enhancements (Stage 9) and checkpoint ensembles (Stage 11) did not provide a better protected CER/WER pair. These stages combine multiple changes, so they are sequential comparisons rather than isolated causal ablations.

Khmer's implicit word boundaries can amplify character errors. The earlier NFC/ICU analysis counted 317 substitutions, 278 deletions and 114 insertions. KHCWER test WER of 26.48% remains a limitation. The difference from ICU WER reflects rescoring, not improved predictions. Repeated selection on 194 validation lines may overfit that split. Future work should improve visual resolution, character-cluster modeling and handwriting diversity, using a new independent evaluation split. Use approved private error examples in the group paper.

### References (merge and renumber in group paper)
[1] Cui et al., “PaddleOCR 3.0 Technical Report,” arXiv:2507.05595, 2025. https://arxiv.org/abs/2507.05595
[2] A. Graves, S. Fernández, F. Gomez, and J. Schmidhuber, “Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks,” ICML, 2006. https://doi.org/10.1145/1143844.1143891
[3] Unicode Consortium, “ICU User Guide: Boundary Analysis.” https://unicode-org.github.io/icu/userguide/boundaryanalysis/

[4] Keosaly, “KHCWER: Khmer OCR Evaluation Metrics,” GitHub, commit 17e44f0. https://github.com/keosaly/KHCWER
