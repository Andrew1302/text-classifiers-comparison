# Implementation plan

Read `CLAUDE.md` first. Phases 0-4 (section 5) run end to end in one session. Phases 5 and 6 are gated: stop and ask Andrew before starting them.

## 1. What the statement asks (summary of `enunciado_pcs3838_trab_final.pdf`)

- Dataset: ToLD-Br (approved), binary or multiclass supervised classification.
- Three distinct general-purpose encoders from the Hugging Face Hub, suited to Portuguese. Not allowed: domain/task-specialized encoders or encoders already fine-tuned on this dataset.
- Libraries: Transformers (mandatory for encoders), scikit-learn (classifiers and metrics), PyTorch if needed.
- Encoders frozen, producing one vector per text. On top: `LogisticRegression` and `MLPClassifier`. Six configurations (3 x 2). Explain how one vector per text was obtained and justify training choices.
- Stratified 5-fold CV, same folds for all experiments. Study the method and its limitations (sklearn cross-validation guide).
- Per configuration: accuracy, precision, recall, F1 per fold with mean and standard deviation (macro average too if multiclass); confusion matrix heatmap with named classes built from validation predictions (`ConfusionMatrixDisplay`); a consolidated table comparing the six configurations.
- Notebook `.ipynb`, commented, sections, short cells, delivered executed with results and plots visible. Save fitted weights to avoid recomputation.
- Report PDF (pt-BR): (i) dataset origin, authors, purpose, construction, up to 1.5 pages; (ii) brief presentation of the encoders, authors and novelties; (iii) procedures and parameters; (iv) metrics, tables, confusion matrices; (v) discussion and conclusions.
- Submission: ZIP with PDF, executed notebook and files needed for the results; large files via external link noted in the notebook. Names `13680150_12552645_13681252.pdf` / `.zip`.

## 2. Decisions (already made; do not revisit without evidence)

### Task: binary version

Multilabel ToLD-Br is multi-label (counts 0-3 per category, categories co-occur) and heavily skewed, which fits neither "multiclass" nor a single confusion matrix. Binary label, as in Leite et al. (2020): toxic if at least one of the three annotators flagged any of the six categories, i.e. `label = (homophobia + obscene + insult + racism + misogyny + xenophobia) > 0`. Expected: 21,000 tweets, 9,255 toxic (44.1%), 11,745 non-toxic (Leite et al. 2020, Table 6). Positive class for precision/recall/F1: toxic (1).

### Data source

`ToLD-BR.csv` from the authors' GitHub repo (https://github.com/JAugusto97/ToLD-Br), downloaded from a raw URL pinned to a commit hash (resolve with `git ls-remote`). Columns: `text,homophobia,obscene,insult,racism,misogyny,xenophobia`. Do not use `datasets.load_dataset("JAugusto97/told-br")`: the Hub repo only has a loading script, which recent `datasets` versions no longer run. Save the file to `data/` with its sha256. Parse with `pandas.read_csv` and assert the row count; if parsing misbehaves (embedded newlines, stray commas), fix the parser options, never drop rows silently.

### Encoders

| slug          | Hugging Face id                              | role in the comparison                                                              | reference                            |
| ------------- | -------------------------------------------- | ----------------------------------------------------------------------------------- | ------------------------------------ |
| `bertimbau` | `neuralmind/bert-base-portuguese-cased`    | monolingual PT-BR BERT (brWaC)                                                      | Souza, Nogueira, Lotufo, BRACIS 2020 |
| `mbert`     | `google-bert/bert-base-multilingual-cased` | same architecture, multilingual pretraining (Wikipedia, 104 languages)              | Devlin et al., NAACL 2019            |
| `xlmr`      | `FacebookAI/xlm-roberta-base`              | multilingual, RoBERTa recipe (no NSP), CommonCrawl CC-100, 250k SentencePiece vocab | Conneau et al., ACL 2020             |

All base size, hidden 768. BERTimbau and mBERT are the two models Leite et al. fine-tuned, so the frozen vs fine-tuned comparison is direct. Record each model's commit hash (`config._commit_hash`) in the embedding metadata.

### One vector per text

`last_hidden_state` of the last layer, mean pooling over tokens with `attention_mask == 1` (special tokens included, padding excluded), cast to float32. Justification: averaging contextual embeddings is the standard frozen-feature choice and was consistently at least as good as the [CLS] vector (Reimers & Gurevych, EMNLP 2019, SentEval table; Li et al., EMNLP 2020); XLM-R's `<s>` token was never trained as a sentence summary (no NSP). No text preprocessing: mentions are already anonymized as `@user` and the models are cased.

`max_length`: compute the token-length distribution per tokenizer; use 128 if it truncates at most 1% of tweets for every tokenizer, otherwise the smallest power of two that does. Report the truncation rate in the notebook.

Batching: sort texts by token length, batch, then restore the original order (speeds up CPU a lot). `batch_size` 64 on GPU, 32 on CPU.

### Folds

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the binary label, after deduplication. Saved as `folds.csv` (`row_id, fold`). Every configuration reads this file.

### Duplicates

Count exact duplicate texts (after `strip()`). Drop duplicates keeping the first occurrence, so the same text never sits in both training and validation. Report how many were removed and how many duplicate groups had conflicting labels. If more than 5% of rows are duplicates, stop and ask.

### Classifiers (fixed a priori)

Both wrapped as `Pipeline([("scaler", StandardScaler()), ("clf", ...)])`.

- LR: `LogisticRegressionCV(Cs=10, cv=StratifiedKFold(3, shuffle=True, random_state=42), scoring="f1_macro", max_iter=5000, n_jobs=-1, random_state=42)`. C chosen by inner CV on the outer training part only. Record the chosen C per fold.
- MLP: `MLPClassifier(hidden_layer_sizes=(256,), activation="relu", solver="adam", alpha=1e-3, batch_size=256, learning_rate_init=1e-3, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, max_iter=200, random_state=42)`. Early stopping uses a split of the outer training part. Record `n_iter_` and `best_validation_score_` per fold; a `ConvergenceWarning` must be investigated, not suppressed.

Classes are close to balanced (44/56): no resampling, no class weights.

### Metrics

Per fold: accuracy, precision, recall, F1 (positive class = toxic, `zero_division=0`) and F1 macro (the paper's metric). Mean and sample standard deviation (ddof=1, state it). Confusion matrices from out-of-fold predictions (each tweet predicted exactly once), labels `["Não tóxico", "Tóxico"]`, counts.

Reference results (fine-tuned, single 80/10/10 split, so not directly comparable; Leite et al. 2020, AACL-IJCNLP, https://aclanthology.org/2020.aacl-main.91/): BoW+AutoML macro-F1 0.74, BR-BERT 0.76, M-BERT-BR 0.75.

## 3. Package design

Logic in `src/textclf/`, tests in `tests/`, notebook only orchestrates. Suggested modules (adjust names if a clearer split appears, but keep one responsibility per module and no single-use abstractions):

| module             | contents                                                                                                                                                                                                                                                                                                                                     |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `config.py`      | `EncoderSpec` dataclass (slug, hf_id, display name), `ENCODERS` tuple, `Paths` dataclass (base dir, smoke flag, derived subfolders), `SEED`, `N_FOLDS`, `CLASS_NAMES = ("Não tóxico", "Tóxico")`                                                                                                                              |
| `data.py`        | `download_toldbr()` (pinned URL, sha256 check), `load_toldbr()` → DataFrame `text, label`, `deduplicate()` → frame + small report (removed rows, conflicting groups)                                                                                                                                                               |
| `folds.py`       | `load_or_make_folds()`, `fold_balance()` → per-fold class ratio table                                                                                                                                                                                                                                                                   |
| `encoders.py`    | `FrozenEncoder` class: built from an `EncoderSpec`; loads tokenizer and model frozen on the right device; `token_lengths()`, `encode()` (length-sorted batches, masked mean pooling, order restored), `encode_cached()` (writes/reads `.npy` + `.json` metadata, raises if the stored text hash differs from the current data) |
| `classifiers.py` | hyperparameters as module constants, `build_classifier(name)` → `Pipeline(StandardScaler, clf)` for `"logreg"` and `"mlp"`                                                                                                                                                                                                          |
| `experiment.py`  | `CrossValidationExperiment` class: one (encoder, classifier) pair over the shared folds; `run()` fits or loads each fold's model, records metrics, fit time, chosen C / n_iter, out-of-fold predictions and probabilities; returns an `ExperimentResult` (per-fold frame, OOF frame)                                                   |
| `metrics.py`     | `fold_metrics()`, `summarize()` (mean and std, ddof=1), `consolidated_table()`, export to Markdown/LaTeX                                                                                                                                                                                                                               |
| `plots.py`       | class distribution, confusion matrix grid (2x3) and individual figures                                                                                                                                                                                                                                                                       |

Tests (`uv run pytest`; `-m slow` for the ones that download real models):

- `data`: binary label rule on a toy frame; dedup keeps the first occurrence and counts conflicting groups.
- `folds`: every row in exactly one validation fold; stratification within 1 pp; same seed gives the same folds; reload returns the saved assignment.
- `encoders` (with a tiny model such as `hf-internal-testing/tiny-random-bert`, plus a tiny XLM-R-style model if one exists): a text encoded alone equals the same text inside a padded batch (padding is excluded from the mean); output order equals input order when lengths are shuffled; shape and dtype; cache round trip; cache with a different text hash raises.
- `classifiers`: the scaler is inside the pipeline; both pipelines fit a separable synthetic problem with high accuracy.
- `experiment`: on synthetic features, OOF predictions cover every row exactly once; a second run loads the cached models without refitting and returns identical numbers.
- `metrics`: values on a hand-computed example; `summarize` uses ddof=1.
- slow: `FrozenEncoder` with BERTimbau on three short tweets returns `(3, 768)`, finite.

## 4. Notebook outline

Section headers in pt-BR; each section is one or two lines of text plus short code cells.

0. Identificação: names, NUSP, repo link.
1. Configuração: Colab detection and import path, `SMOKE`, `FORCE_RECOMPUTE`, device, paths.
2. Dados: load, binary label, dedup report, class distribution (table + plot).
3. Folds: build/load, balance table.
4. Encoders, um vetor por texto: short bullet list (frozen, last layer, masked mean pooling, max_length and truncation rate); token-length table; embeddings for the three encoders (cached).
5. Classificadores: short bullet list justifying the hyperparameters.
6. Validação cruzada: run the six experiments.
7. Resultados por fold: six tables.
8. Matrizes de confusão: 2x3 grid.
9. Tabela consolidada.
10. Comparação com Leite et al. (2020): their numbers next to ours, one or two lines of caveats.
11. Ambiente: library versions and runtimes.

## 5. Phases

Phases 0-4 run end to end in one session. Phases 5 and 6 are gated: stop and ask Andrew first.

### Phase 0: setup

- Read both PDFs.
- `uv init --lib --python 3.12` (src layout, package `textclf`). `uv add torch transformers scikit-learn pandas numpy matplotlib joblib`; `uv add --dev pytest jupyter nbconvert ipykernel`. If `nvidia-smi` shows an NVIDIA GPU, configure the CUDA torch wheel; otherwise CPU.
- `.gitignore` per `CLAUDE.md`, folder layout.
- Accept: `uv run python -c "import torch, transformers, sklearn, textclf"` prints versions and `torch.cuda.is_available()`. Commit.

### Phase 1: package and tests

- Implement the modules of section 3 and their tests.
- Data checks run against the real CSV: 21,000 raw rows, 9,255 toxic before dedup; dedup report; if duplicates exceed 5% of rows, stop and ask.
- Decide `max_length` from the real token-length distribution of the three tokenizers (rule in section 2).
- Accept: `uv run pytest` and `uv run pytest -m slow` pass. Commit.

### Phase 2: notebook in SMOKE mode

- Write the notebook per section 4. `SMOKE=1`: stratified sample of 600 rows, outputs to `artifacts_smoke/`.
- Accept: `SMOKE=1 uv run jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 classificacao_toldbr.ipynb --output smoke_run.ipynb` passes (do not commit `smoke_run.ipynb`); outputs look sane; the notebook reads cleanly (little text, short cells). Commit.

### Phase 3: full run

- Timing probe: encode 500 real tweets per encoder and print the extrapolated total.
- Execute the notebook headless on the full data in the background with a log. A long run is fine.
- Accept: all artifacts present; `classificacao_toldbr.ipynb` saved executed with outputs. Commit (no embeddings or models).

### Phase 4: verification

1. `scripts/verify_results.py --artifacts artifacts`, written independently of `textclf` (reads the files, uses sklearn directly):
   - folds: each row in one fold, stratification within 1 pp, the same fold hash recorded for every configuration;
   - embeddings: shape, finite, text hash equals the current data's;
   - recomputes every per-fold metric from `oof_predictions.csv` and matches `per_fold.csv` (abs diff < 1e-12);
   - reloads every `joblib` model, predicts its validation fold from the saved embeddings, matches the stored predictions exactly;
   - confusion matrix totals equal N per configuration;
   - each configuration beats the majority-class baseline in accuracy and macro-F1; flags (does not fail) any macro-F1 above 0.80, which would beat the paper's fine-tuned 0.76 and suggests leakage.
2. Idempotency: rerun the notebook headless with caches; identical numbers, short runtime.
3. Fresh-context review: spawn a subagent with no prior context. Give it the statement PDF, this plan, `CLAUDE.md`, the package and the executed notebook; ask it to check the requirements checklist, the methodology invariants, code organization and the notebook's readability, returning concrete findings. Fix them, rerun what they touch.
4. Report to Andrew: what was built, the consolidated table, evidence of each check, what could not be verified (e.g. Colab execution). Commit and push.

### Phase 5: report (gated)

Write in LaTeX following the related academix writing and LaTeX skills the results properly, following what the enunciado asks. Outline: (i) ToLD-Br: authors, purpose, collection (tweets, August 2019, keyword and user-based), annotation (42 annotators, 3 per tweet, Krippendorff's alpha), binary aggregation rule, class balance, dedup decision, up to 1.5 pages; (ii) one paragraph per encoder; (iii) pooling, max_length, folds, pipelines, hyperparameters; (iv) consolidated table, per-fold tables (appendix if long), confusion matrices; (v) monolingual vs multilingual, LR vs MLP, frozen vs fine-tuned (paper), CV limitations (overlapping training sets make fold scores dependent, so the std understates uncertainty; no unbiased variance estimator for k-fold, Bengio & Grandvalet 2004), conclusions.

### Phase 6: packaging (gated)

`13680150_12552645_13681252.zip` with the PDF, executed notebook, `src/`, `data/`, `artifacts/folds.csv`, `artifacts/results/`, `artifacts/models/`, `pyproject.toml`, `uv.lock`, `scripts/`. Embeddings via a Drive link written in the notebook. Check the ZIP opens and its size.

## 6. Requirements checklist

| #  | Requirement (statement section)                                                        | Where it is met                          |
| -- | -------------------------------------------------------------------------------------- | ---------------------------------------- |
| 1  | Names and NUSP of all members (1, 8)                                                   | notebook section 0, report, file names   |
| 2  | Three distinct general-purpose encoders suited to PT, none fine-tuned on ToLD-Br (2.2) | notebook section 4 + decisions           |
| 3  | Transformers for encoders; sklearn / PyTorch only (3)                                  | imports                                  |
| 4  | Encoders frozen (4)                                                                    | `FrozenEncoder`, notebook section 4    |
| 5  | LR and MLPClassifier, 6 configs (4)                                                    | notebook sections 5-6                    |
| 6  | How one vector per text was obtained, training choices justified (4)                   | notebook sections 4-5 markdown           |
| 7  | Stratified 5-fold, same folds everywhere (5)                                           | notebook section 3, tests, verify script |
| 8  | Per-fold accuracy, precision, recall, F1 with mean and std (5)                         | notebook section 7                       |
| 9  | Confusion matrix heatmap, named classes, validation predictions (5)                    | notebook section 8                       |
| 10 | Consolidated table of the six configs (5)                                              | notebook section 9                       |
| 11 | Notebook commented, sections, short cells, executed with outputs (7)                   | final notebook (+ `src/` in the ZIP)   |
| 12 | Weights saved to avoid recomputation (7)                                               | `artifacts/models`, embeddings cache   |
| 13 | Report items (i)-(v) (6)                                                               | phase 5                                  |
| 14 | ZIP/PDF naming and contents (8)                                                        | phase 6                                  |
