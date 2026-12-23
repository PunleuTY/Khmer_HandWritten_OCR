# Team integration and release checklist

## Git (recommended)
Use the team repository if you have collaborator permission. Ask the team leader which branch is the integration target (`main`, `dev`, or another agreed name). Do not push directly to the shared branch without review.

```bash
git clone <TEAM_REPO_URL>
cd <TEAM_REPO_FOLDER>
git fetch origin
git switch -c feature/ppocrv5 origin/<TEAM_INTEGRATION_BRANCH>
```

Replace all angle-bracket placeholders with actual names. Copy the contents of the extracted `ppocrv5_contribution` folder into `models/ppocrv5/` inside that checkout (or the team's agreed folder). Then:

```bash
git add models/ppocrv5
git diff --cached --stat
git commit -m "Add Khmer PP-OCRv5 training, evaluation and demo"
git push -u origin feature/ppocrv5
```

Open a pull request on GitHub with base = team integration branch and compare = `feature/ppocrv5`. Ask a teammate to review before merge. If you do not have write permission, fork the team repo and create your feature branch in the fork, then open a cross-fork PR to the team repo. No independent unrelated repo is required unless your instructor/team asks for one.

## Model release
Create an authorized model repository (private initially) at Hugging Face. Upload the unchanged `Stage10_best_model.zip` and `model/HF_MODEL_CARD.md` as `README.md`. Provide access to the teacher and team. Update the actual URL in `model/manifest.json` and team README. Verify that the teacher can open it. Keep the archive outside ordinary Git. Obtain permission before making the weights, learned language priors, prediction texts or student data public. Do not upload raw training/test labels or credentials.

## Team paper and slides
The group has five members. The supplied paper draft and slides cover only the PP-OCRv5 member, not the entire paper or presentation. Paste the methods and discussion into the actual ACET template, consolidate references, add each member's official test metrics and the group's zero-shot baseline, and keep the entire group paper to 4–6 pages excluding references. Export the combined slide deck to PDF. Confirm identical WER segmentation and Unicode normalization for all models. Use the 217-row, two-column submission CSV; keep detailed evidence privately.

## Final checks
- Source code and README merged and accessible to teacher.
- Actual model URL added and accessible; archive hash matches manifest.
- Test prediction CSV has 217 unique line IDs.
- Run the demo on at least one fresh line image, check widget/manual path fallback.
- Team paper and presentation exported and reviewed.
- Do not train/tune on the official test set after reviewing its results.

Use `results/khcwer_summary.csv` for the group results and script breakdown. Confirm all members use macro KHCWER through the shared evaluator (same pinned commit and versions). Earlier ICU results are retained only for historical development comparisons.
