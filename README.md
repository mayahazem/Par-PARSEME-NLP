# Par-PARSEME: French multiword-expression paraphrasing

NLP Final Project — Fall 2026

## Goal
Given a French sentence, generate a paraphrase that replaces its target multiword expression (MWE) while preserving meaning. Minimal paraphrases retain the original wording as much as possible; creative paraphrases may change wording and syntax more freely. The model receives the raw sentence and style instruction, not the annotated MWE or the reference. Gold MWE parts are used for evaluation.

## Quick start (for the student and reviewer)

1. Extract the project ZIP and open this folder. Put the two original task JSON files in `data/`: see [data instructions](data/README.md).
2. Open [Final_NLP_Project.ipynb](Final_NLP_Project.ipynb) in Jupyter / VS Code using a CUDA-capable Python environment, or follow the Colab instructions below.
3. Run the notebook from top to bottom. It calls the documented Python modules, runs all six approaches, compares validation and test scores, and generates the blind rehearsal. Results go to a new timestamped directory under `runs/`.

The original completed notebook is kept separately by the student; this is the streamlined reproduction version. The saved aggregate numbers from the original notebook are in [recorded_results](recorded_results/README.md). They are **not** new results from this refactor.

## Environment and reproducibility

Original run: Python 3.13.18, CUDA 13.0, Tesla T4 (14.56 GiB VRAM), PyTorch 2.14.1+cu130. A GPU is required for QLoRA and the 4-bit 7B model. A T4-class 15/16 GB runtime with sufficient disk and access to the Hugging Face model hub is recommended; the local 4 GB laptop GPU is not a reliable full-experiment environment.

Install a CUDA-enabled PyTorch build compatible with your platform first, or use a Colab GPU runtime with CUDA PyTorch already installed. Dependencies recorded in the original notebook are pinned in `requirements.txt`; bitsandbytes, scikit-learn and notebook utilities were not version-logged, so exact pins for those packages are unavailable. Model checkpoint names are preserved; upstream commit revisions were not logged. The new environment and model revisions can therefore change numeric results. Dependency resolution and the full GPU run have not yet been tested in this refactor.

From the project folder:

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python tests/smoke_test.py
python experiments.py
```

The smoke test requires only pandas, NumPy and scikit-learn (and the supplied data). The copy gate is exactly zero without downloading BERTScore. The full run downloads the models, fine-tunes one model, and computes BERTScore. It saves model predictions, metric tables, QLoRA adapter, training history, environment versions, and selection summary. Use `python experiments.py --skip-blind` if only evaluating validation/test. Use `--data-dir PATH` for an external authorized dataset folder. Optional `--output-dir PATH` must be a new directory.

### Google Colab

- Open the extracted notebook in Colab and choose **Runtime → Change runtime type → T4 GPU** (or another compatible GPU).
- Upload the ZIP and both JSON files to Colab's Files pane. Run the optional setup code in the notebook to extract the repo, copy the input JSONs to its data folder and set the working directory. Then install the dependencies in the GPU runtime, restart the runtime if required, and rerun the setup/check cells.
- Run the six experiment cells sequentially. Keep the generated `runs/` files in persistent storage if you need to disconnect. Files in Colab's temporary runtime disappear on reset.

In VS Code, select your own CUDA-enabled virtual environment as the Jupyter kernel. To avoid filling C:, set `HF_HOME` to a directory on G: **before importing Transformers**, e.g. in PowerShell: `$env:HF_HOME="G:\hf_cache"`. Do not add machine-specific paths to the shared project.

## Dataset and splitting

| Split | Unique source sentences | Labeled input–reference pairs |
|---|---:|---:|
| Training | 65 | 123 |
| Validation | 15 | 29 |
| Test | 15 | 28 |
| Total | 95 | 180 |

The split is stratified by MWE type, at the source-sentence level, with seed 42. NID: 65; VID: 22; AdjID: 8. All sentences have minimal references and 85 also have creative references. Missing creative labels are not empty strings; only present references form supervised pairs. The normalization checks annotated/raw text for consistency, but generation uses original `raw_text`. No original sentence appears in multiple splits. Three demonstrations per style are sampled from the training split with seed 42.

## Experiments

| Approach | How it works | Evaluation |
|---|---|---|
| Copy baseline | Return the source unchanged | Validation, test |
| Qwen 1.5B zero-shot | Style instruction, no demonstrations | Validation, test |
| Qwen 1.5B few-shot | Same model and instruction, plus three training demonstrations of the requested style | Validation, test |
| Qwen 1.5B QLoRA | 4-bit NF4 base model plus trainable LoRA adapters, response-only loss | Train, validation, test |
| Qwen 7B zero-shot | 4-bit larger instruction model | Validation, test |
| Qwen 7B two-step | Identify MWE and its contextual meaning, then paraphrase using that analysis | Validation, test |

The pretrained approaches do not update weights, so train-set metrics are unnecessary. QLoRA uses training pairs to update adapters, validation loss to select the best checkpoint (early stopping patience 2), and test pairs to report generalization. Parameters: rank 8, alpha 16, dropout 0.05, all seven projection types; AdamW, learning rate 5e-5, batch size 2, accumulation 4, cosine scheduling, 8 warmup steps, weight decay 0.01, 10 maximum epochs, FP16, seed 42. The initial original run completed 6 epochs and selected epoch 4. All inference uses greedy decoding with at most 128 new tokens.

## Evaluation and results

The primary local proxy is **approximate MWE-gated BERTScore**: BERTScore F1 (French/multilingual BERT) multiplied by a gate that is 0 for a copy or a prediction retaining all original MWE parts in order, otherwise 1. Results are averaged and multiplied by 100. Other metrics are idiom removal rate, exact normalized copy rate, richness (distinct novel words), Shannon evenness and Shannon entropy over novel words. They are computed overall and separately for the two styles. The gate is surface-form based, so it cannot establish semantic correctness or handle all inflections; BERTScore alone cannot enforce MWE replacement. These are **not verified official shared-task scores**.

Recorded original validation/test scores (approximate gate, 0–100):

| Approach | Validation | Test |
|---|---:|---:|
| Copy | 0.00 | 0.00 |
| Qwen 1.5B zero-shot | 72.62 | 60.11 |
| Qwen 1.5B few-shot | 68.54 | 35.90 |
| Qwen 1.5B QLoRA | 42.35 | 26.48 |
| Qwen 7B zero-shot | 49.39 | 43.86 |
| Qwen 7B two-step | 61.89 | 58.94 |

The original winner is **Qwen 1.5B zero-shot**, selected by validation score, not test score. Small data and one internal split limit the strength of conclusions. The 7B zero-shot model performed best on the creative validation subset, but the project uses a single overall winner. This project has already inspected its holdout test scores; that internal set should not be presented as a previously unseen official challenge set.

## Blind rehearsal

Generate minimal and creative outputs for all 95 source records, retaining `source_sent_id` for matching. This produces 190 predictions. The local evaluation joins the 180 available references; 10 creative predictions have no reference, so they are not scored. All 95 blind source sentences overlap the labeled dataset, including 65 training sentences. The resulting score (original 73.41) is not an independent test result or leaderboard score. `runs/.../blind_predictions.csv` is a local inspection/export file, **not a verified submission format**. Convert it only after checking the official competition's format, upload procedure and current eligibility.

## Repository structure

- `Final_NLP_Project.ipynb` – ordered notebook interface for the experiment workflow.
- `data_preparation.py` – loading, validation, stratification, pair construction and blind inputs.
- `methods.py` – original French prompts and metric implementations.
- `qlora.py` – quantization, LoRA setup, response masking, dynamic padding and training.
- `experiments.py` – generation, evaluation, model selection and blind rehearsal.
- `tests/smoke_test.py` – CPU-only validation using the supplied dataset.
- `recorded_results/` – original aggregate results and QLoRA loss logs, not newly generated scores.
- `requirements.txt` – original recorded package versions and remaining dependencies.
- `data/` – instructions; authorized JSON files supplied separately.

## Team contributions and AI-use declaration

**Before submission:** the team must complete this table truthfully with its members' real names and individual contributions; none have been inferred.

| Member | Contribution |
|---|---|
| Add actual team member | Add actual contribution |
| Add actual team member | Add actual contribution |

AI assistance (ChatGPT) was used for coding guidance, explanation, debugging, organizing the reproducibility package and drafting documentation. Team members must review the code and results and amend this declaration to accurately reflect their actual use of AI, including paper preparation if applicable. This statement is not a claim of human-only authorship or of a new GPU run.

## Verification status

The supplied dataset was checked in a CPU-only workspace: source/pair counts, split disjointness, few-shot isolation, the copy baseline, MWE surface-form matching and blind matching were tested. Python files were syntax-checked. The new package has **not** been run end-to-end with CUDA, Hugging Face weights or the official evaluation service. The recorded CSVs preserve original outputs. Re-run before claiming reproduced model scores.
