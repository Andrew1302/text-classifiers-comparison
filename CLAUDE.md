# text-classifiers-comparison

Final project of PCS3838 (Inteligência Artificial, Poli-USP): compare three frozen Transformer encoders as feature extractors, with LogisticRegression and MLPClassifier on top, for binary toxicity classification on ToLD-Br, using stratified 5-fold cross-validation.

The work is **graded by the professors**, so it must read as the work of careful students, not as AI-generated material. Every piece of code and every result must be easy to explain to someone else in a few sentences: if it is hard to explain, simplify it.

This file overrides the parent `PCS3838/CLAUDE.md` where they conflict: its "Solving activities" and "Deliverable format" sections (docx in `exercicios/`) do not apply here.

## Source of truth

- `enunciado_pcs3838_trab_final.pdf`: the official statement. Every requirement in it must be met; nothing outside it is required. Read it before any work.
- `escolha_dataset_13680150_12552645_13681252.pdf`: the approved dataset choice.
- `PLAN.md`: design decisions, phases, acceptance criteria and the requirements checklist. Follow it; if reality contradicts it, stop and explain with evidence instead of changing the design silently.

Group (always in this order): Gabriel Silva Vilas 13680150, Fabrício dos Reis Ferreira 12552645, Andrew Carvalho de Sá 13681252.

## Language

- **English**: code, identifiers, comments, docstrings, printed messages, notebook markdown, figure and table labels, commit messages.
- **Brazilian Portuguese**: `README.md` and the report.

## Writing style

Applies to code, docstrings, printed text, notebook markdown, README and report.

- Self-explanatory code over comments. Comments are a last resort, one line at most, only where the code cannot state the intent itself. No comments that restate the code, no banner comments.
- Docstrings: one line where possible, stating what the function does, not how.
- Impersonal prose. No second person, no marketing or casual tone. First-person plural is acceptable in explanatory text.
- Descriptive, unabbreviated names in the domain's terms (`toxic_ratio`, `out_of_fold_predictions`, `encoder_spec`).
- No emojis. No AI-assistant phrasing ("Let's dive in", "robust", "seamless", "comprehensive", "leverage", "it's worth noting"). No sentences that announce what comes next, no rhetorical effect phrases, no recaps, no triads for rhythm, no bold scattered through text.
- Every sentence carries information. Every claim about results is backed by a number from the artifacts; a hypothesis is labelled as one.
- Portuguese text (README, report): short sentences, concepts named in Portuguese with the English acronym in parentheses the first time (Regressão Logística (LR), Perceptron Multicamadas (MLP), Validação Cruzada (CV)), no English calques ("realizar", "performar", "endereçar", "robusto").
- Error and status messages are terse and factual.

## Code organization

- All logic lives in the package `src/textclf/`; the notebook imports it, calls it and shows results. No helper definitions in the notebook.
- Classes only where they hold state or a lifecycle (an encoder with its tokenizer, model and device; an experiment that runs the folds and caches models), at most one small class per concern. Plain functions for stateless steps. No speculative options, wrappers, base classes or configuration the experiment does not use.
- Small modules, one responsibility each.

## Notebook

One notebook, `toldbr-frozen-encoders.ipynb`, runs top to bottom on a fresh Colab runtime and locally.

1. Title, one-paragraph goal, group members with NUSP, and an "Open in Colab" badge pointing to the file on `main` (`https://colab.research.google.com/github/Andrew1302/text-classifiers-comparison/blob/main/toldbr-frozen-encoders.ipynb`).
2. Setup cell: detects Colab; on Colab installs the package with `%pip install -q --no-deps "git+https://github.com/Andrew1302/text-classifiers-comparison@main"` (`--no-deps` because Colab already ships torch, transformers, scikit-learn, pandas, matplotlib and joblib, and reinstalling torch breaks its CUDA build); sets flags (`SMOKE`, `FORCE_RECOMPUTE`), device and paths; silences library noise (`HF_HUB_DISABLE_PROGRESS_BARS=1`, `transformers` logging at error level).
3. Sections as in `PLAN.md` §4: short cells, mostly calls into `textclf`, at most two or three lines of markdown per section. The two explanations the statement requires (how one vector per text is obtained; why the training choices) are short bullet lists.
4. References in markdown next to the step that uses them (paper, dataset repository and commit, model ids), and a references section at the end.
- Outputs are short and readable: tables as DataFrames, no debug prints, no warnings left in the outputs (a warning is fixed or its cause explained, never just suppressed).
- The committed notebook keeps its outputs: they are the evidence cited by the README.

## Environment

- Everything through `uv`: `uv add` for dependencies (never edit `pyproject.toml` by hand, never `pip` locally), `uv run` for Python, pytest, ruff, Jupyter and nbconvert. Python pinned to the Colab runtime version (3.13; check with `!python --version` on Colab if in doubt). Commit `uv.lock`.
- Device chosen automatically (`cuda` if available). fp16 autocast only on CUDA (the T4 has no bf16).
- `uv run ruff check` and `uv run ruff format` clean before each commit.
- Long runs go in the background with a log file; poll the log instead of blocking.

## Running on Colab

Used for the fresh-runtime check of the notebook. The `colab` CLI ([googlecolab/google-colab-cli](https://github.com/googlecolab/google-colab-cli)) is installed in WSL Ubuntu (it does not support Windows): call it as `wsl.exe -d Ubuntu -- bash -lc 'colab ...'`; the repository is at `/mnt/c/Users/Andrew/Msc/disciplinas/grad/PCS3838/text-classifiers-comparison`.

```bash
colab usage                                   # compute balance before running
colab new -s pcs3838 --gpu T4                 # omit --gpu when a CPU is enough
colab exec -s pcs3838 --timeout 1800 --env HF_HUB_DISABLE_PROGRESS_BARS=1 --env SMOKE=1 -f toldbr-frozen-encoders.ipynb
colab stop -s pcs3838                         # always, even after a failure
colab sessions && colab usage                 # confirm nothing is left running
```

- `colab exec -f` writes `<notebook>_output.ipynb` next to the notebook. For the check run, inspect it and delete it; never commit it and never move it over the local full-run notebook.
- The Colab install pulls the package from GitHub `main`, so push before a Colab run.
- Use as little Colab compute as possible: free tier, T4 only, stop the session right away. Long Colab jobs: `nohup ... > /content/<job>.log 2>&1 &` and poll; long `colab exec` connections from WSL sometimes drop.

## Layout

```
src/textclf/                  the package (PLAN.md §3)
tests/                        pytest suite
scripts/verify_results.py     independent check of the artifacts
data/                         ToLD-BR.csv (pinned download) + sha256
artifacts/                    full-run outputs (only results/ is committed)
  folds.csv
  embeddings/<slug>.npy + <slug>.json
  models/<slug>__<classifier>__fold<k>.joblib
  results/                    per_fold.csv, summary.csv, oof_predictions.csv, tables/
artifacts_smoke/              SMOKE outputs (gitignored)
images/                       figures used by the README
toldbr-frozen-encoders.ipynb
README.md                     pt-BR, explanations, results, analysis, comparison with the paper
```

## Methodology invariants (never break)

- Encoders are frozen: `model.eval()` + `torch.inference_mode()`, no gradient, no weight update, no fine-tuning.
- One fold assignment (`folds.csv`), computed once, used by all six configurations.
- Every fitted transform (StandardScaler, hyperparameter search) lives inside an sklearn `Pipeline` fitted on the training part of each outer fold only.
- Hyperparameters are fixed in `PLAN.md` before looking at outer-fold results. Iterating means fixing bugs, convergence problems and presentation, never tuning on outer validation scores. If a change is needed (e.g. MLP not converging), justify it with training-side evidence only and record it in the notebook and README.
- Embedding rows stay aligned with data rows: any reordering (length sorting) is undone and checked.
- Cache everything expensive (embeddings, fitted models, results) and reload it when present; `FORCE_RECOMPUTE` redoes it.

## Verification

Done means verified, not written. Each phase in `PLAN.md` has acceptance criteria: run them and show the evidence (command, output, numbers). Correctness checks live in the package (clear errors on invalid state) and in `tests/` (`uv run pytest`); the notebook shows only the checks a grader cares about (dataset counts, fold balance). Before declaring the work finished: test suite, `scripts/verify_results.py`, final clean full run, Colab fresh-runtime check, and a fresh-context review by a subagent.

## Git

- Conventional commits in English (`feat(encoders): ...`, `fix: ...`, `docs(readme): ...`), one or more per phase.
- **No AI attribution**: never add `Co-Authored-By` trailers or "Generated with" lines. Commits are authored by the student only.
- Never commit embeddings, fitted models, `artifacts_smoke/`, `*_output.ipynb`, the venv or credentials.
