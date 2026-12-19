# Par-PARSEME — French Idiom Paraphrasing

**SemEval 2027 Task 4 | NLP Final Project, Fall 2026**

## Project overview

The goal is to paraphrase French multiword expressions (MWEs) while preserving the sentence's meaning. The system supports two styles: **minimal** (change only what is necessary) and **creative** (allow broader reformulation). The project compares six approaches implemented in the original, self-contained Jupyter notebook, including instruction prompting and QLoRA fine-tuning.

## Dataset

The project uses the French Par-PARSEME data supplied for the task:

- `train.json`: 95 sentences, with 95 minimal and 85 creative reference paraphrases (180 labeled pairs).
- `train.blind.json`: 95 source sentences and their source identifiers, without reference labels.

The annotation marks MWE parts using brackets. The notebook extracts these parts, checks and normalizes text for comparison, creates input–reference pairs, and stratifies by expression type (NID, VID and AdjID). Generation uses the original raw sentence and requested style, not the annotated MWE or gold reference.

| Partition | Source sentences | Labeled pairs |
|---|---:|---:|
| Training | 65 | 123 |
| Validation | 15 | 29 |
| Internal test | 15 | 28 |
| **Total** | **95** | **180** |

The sentence-level split uses `random_state=42` and prevents the two styles of a sentence from appearing across different partitions. There is no source-sentence overlap between the three internal splits. Ten sentences have no creative reference; no missing reference is fabricated.

Use authorized copies of the dataset from the course or official task organizers. The data are not included in these documentation files; check the task's redistribution terms before uploading the original data or notebook outputs publicly.

## Methods

| Approach | Description |
|---|---|
| Copy baseline | Returns the source sentence unchanged. |
| Qwen2.5-1.5B zero-shot | Direct style-specific instructions, no training or examples. |
| Qwen2.5-1.5B few-shot | Same prompt and checkpoint, with three fixed training examples per style. |
| Qwen2.5-1.5B QLoRA | Adapts a 4-bit quantized base model using LoRA. |
| Qwen2.5-7B zero-shot | Direct prompting of the larger 4-bit model. |
| Qwen2.5-7B two-step | First identifies and explains the MWE, then paraphrases the sentence. |

Few-shot demonstrations are selected only from training with seed 42. QLoRA training also uses seed 42; the original configuration uses NF4 4-bit double quantization, FP16, LoRA rank 8, alpha 16, dropout 0.05, learning rate 5e-5, batch size 2, gradient accumulation 4, AdamW, cosine scheduling, eight warmup steps and a maximum of ten epochs with early stopping (patience 2). Only assistant-response tokens contribute to the training loss. The recorded run stopped after six epochs, selecting the checkpoint at epoch 4 by validation loss. Inference uses greedy decoding with up to 128 new tokens.

## Evaluation and recorded results

The notebook computes approximate MWE-gated BERTScore (primary local metric), idiom removal rate, copy rate, richness, Shannon evenness and Shannon entropy. It reports aggregate and style-specific scores. The local gate penalizes unchanged outputs and outputs that retain all annotated MWE parts in the original order. It is a heuristic rather than a verified official scorer.

| Approach | Validation gated F1 | Internal test gated F1 |
|---|---:|---:|
| Copy baseline | 0.00 | 0.00 |
| **Qwen2.5-1.5B zero-shot** | **72.62** | **60.11** |
| Qwen2.5-1.5B few-shot | 68.54 | 35.90 |
| Qwen2.5-1.5B QLoRA | 42.35 | 26.48 |
| Qwen2.5-7B zero-shot | 49.39 | 43.86 |
| Qwen2.5-7B two-step | 61.89 | 58.94 |

Values are original recorded scores on a 0–100 scale, not a newly reproduced run. The zero-shot 1.5B system is selected by **validation** score. Its internal-test idiom removal rate is 71.43%, with no exact normalized copies. QLoRA's training-to-test performance gap suggests overfitting on the small dataset. The paper discusses concrete error examples, including MWE retention and meaning changes.

The copy baseline is our simple local baseline, not the organizer's official baseline. Official metric, organizer baseline and leaderboard performance have not been verified. Report them separately when available; do not present the local scores as official scores.

## Reproducing the original notebook

### Environment

The original experiments were performed in Google Colab with Python 3.13.18, Tesla T4 GPU (14.56 GiB VRAM), CUDA 13.0 and PyTorch 2.14.1+cu130. The original version report is preserved in the notebook. The provided requirements file pins dependencies whose versions were recorded; other required libraries have no verified original version. The original model revisions were not pinned to Hugging Face commit IDs, and results may vary across software or hardware versions. Use a CUDA-capable runtime with sufficient GPU memory, storage, internet access for model downloads, and Google Drive access for the original saving cells.

### Steps

1. Download the original completed notebook, `requirements.txt`, and the two authorized JSON files. The notebook can be named `Final_NLP_Project.ipynb` (the uploaded copy may have a numbered suffix). All experiment code is in this notebook; no separate Python modules are required.
2. Open the notebook in Google Colab. Select **Runtime → Change runtime type → T4 GPU** or an equivalent CUDA GPU. Upload `train.json`, `train.blind.json`, and `requirements.txt` into the session's `/content` folder using the Files sidebar.
3. Before running experiment cells, install the dependencies in the active Colab kernel:

   ```python
   %pip install -r /content/requirements.txt
   ```

   Check that CUDA-enabled PyTorch is present (Colab normally provides it). If needed, install a CUDA-enabled build compatible with your runtime before continuing:

   ```python
   import torch
   print(torch.__version__)
   print(torch.cuda.is_available())
   print(torch.cuda.get_device_name(0))
   ```

   If Colab requests a restart after installation, restart the kernel and check the uploaded files again before continuing.

4. Run the original notebook in order, beginning with data loading. Its existing data path is `/content`. The notebook includes historical installation cells: once requirements have been installed, skip the standalone install-only cells, including the incorrect `!pip install -q evaluate bertscore` command (the correct package is `bert-score`). Keep the cell defining `evaluate_mwe_bertscore`; if necessary, remove only its redundant installation line, not its function or evaluation code. In the environment-check cell, do not execute the three Windows-specific assignments to `HF_HOME`, `TEMP` and `TMP` on Colab; the rest of that cell can be run. These are environment-only adjustments, not changes to the experiments.
5. Confirm the expected split sizes (65/15/15 source sentences and 123/29/28 pairs), zero split overlap, and three training demonstrations for each style. Run the copy, 1.5B zero-shot, few-shot, QLoRA, 7B zero-shot and 7B two-step sections in their original sequence. Do not run a later section if required earlier cells failed.
6. Allow the notebook's Google Drive mount when prompted. It creates the directories below and saves its own predictions, metrics and adapter. Do not load someone else's pickle or a stale backup. The final backup must be generated by the comparison section of the current run before executing the blind restore cell. The original QLoRA checkpoint directory is `/content/qwen_qlora_fresh`; use a fresh runtime to avoid mixing prior checkpoints.
7. Run the final comparison section and check validation/test results separately. Selection uses the validation score only. Proceed to the blind prediction section after the final comparison has completed.

### Expected saved artifacts

The original notebook writes its outputs under `/content/drive/MyDrive/MWE_Project/`:

| Directory | Contents |
|---|---|
| `qwen_qlora_fresh/` | Fine-tuned LoRA adapter, predictions, evaluation tables and training information |
| `qwen7b_zero_shot/` | 7B direct-prompt results |
| `qwen7b_two_step/` | Two-step results |
| `final_comparison/` | Comparison tables, selected-model summary and the backup used by the blind section |
| `blind_results/` | Blind predictions and local evaluation tables |

Save any results you need before disconnecting Colab. This README documents the previously completed notebook; the notebook has not been changed and a fresh end-to-end GPU reproduction has not been performed for this documentation.

## Blind prediction

Both styles are generated for each of the 95 blind records, producing 190 predictions, while preserving `source_sent_id`. Only 180 predictions have a matching labeled reference. The local rehearsal score was 73.41 on the approximate gated metric. All 95 blind source sentences are present in the labeled dataset, so this is a training-data rehearsal, not an independent official test. The generated `blind_predictions.csv` is a local export; follow the official task instructions for submission format and competition evaluation.

## External resources and references

- SemEval 2027 task list: https://semeval.github.io/SemEval2027/tasks
- Qwen2.5-1.5B-Instruct: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- Qwen2.5-7B-Instruct: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct
- Hu et al. (2022), LoRA: https://arxiv.org/abs/2106.09685
- Dettmers et al. (2023), QLoRA: https://arxiv.org/abs/2305.14314
- Zhang et al. (2020), BERTScore: https://arxiv.org/abs/1904.09675

The project uses PyTorch, Hugging Face Transformers/Datasets/Accelerate, PEFT, bitsandbytes, scikit-learn, BERTScore and the analysis libraries listed in the requirements file. The task dataset citation and license should be added using the official task information when confirmed.

## AI-use declaration

ChatGPT was used for implementation guidance, coding/debugging assistance, explanation of model evaluation, and drafting the project paper and documentation. The team is responsible for verifying the code, experiments, reported findings and final writing. Amend this statement to reflect the team's actual use before submission.

## Individual contributions

Complete one row per real team member before submission and mirror it in the paper appendix. Contributions must accurately describe ownership of experiments/model development and optimization, as well as related analysis and writing. Do not claim work that a team member did not perform.

| Team member name | Model implementation / experiment and optimization contribution | Analysis / paper contribution |
|---|---|---|
| [Insert name] | [Actual contribution] | [Actual contribution] |

