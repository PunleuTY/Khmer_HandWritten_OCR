Stage 10: neural candidate reranking, CPU only.
Inputs: train.csv, val.csv, Stage8_best_model.zip, validation_probabilities.npz in one directory. Do not include test labels in model training or tuning.
Dependencies: Linux ICU 76 (libicui18n.so.76), Python, NumPy, pandas, RapidFuzz, PyTorch CPU.
Run these commands sequentially from the extracted source directory (replace DATA and OUT with absolute paths):
python candidates.py --input-dir DATA --output-dir OUT --workers 3
python neural.py --data DATA --folder OUT/selected --epochs 8 --threads 2
python evaluate.py --input-dir DATA --output-dir OUT --workers 3
The base module extracts Stage 8 files into OUT/selected; never use an existing model directory as OUT. Training uses an internal development split of deduplicated training transcriptions, with target-domain lines weighted three times. The original validation cache is used only for candidate generation and selection. Model selection requires no increase in character or word edits; minimizes word edits, then character edits. Candidate generation remains unchanged from Stage 8, and model weights are not altered. Neural scores are averaged log probabilities over Khmer code points for forward and reverse GRUs; no hard vocabulary constraints. All training and decoding are CPU-only. The official test remains untouched. Full final evaluation must be done separately after freezing the selection.
