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

The project uses PyTorch, Hugging Face Transformers/Datasets/Accelerate, PEFT, bitsandbytes, scikit-learn, BERTScore and the analysis libraries listed in the requirements file.

#### Reproducibility Instructions

### 1. Overview

All experiments are implemented in `Final_NLP_Project.ipynb`. The notebook contains the complete experimental pipeline, including data preprocessing, dataset splitting, baseline implementation, model inference, QLoRA fine-tuning, evaluation, error analysis, model selection, and blind prediction generation.

The experiments compare six approaches under the same dataset partitions and evaluation procedure.

### 2. Hardware and Software Requirements

The original experiments were conducted using Google Colab with the following environment:

- GPU: NVIDIA Tesla T4 (approximately 15 GB VRAM)
- Python: 3.13.18
- PyTorch: 2.14.1+cu130
- CUDA: 13.0
- Transformers: 5.24.1
- PEFT: 0.22.0
- BERTScore: 0.3.13

A CUDA-compatible GPU is required to reproduce the complete experimental pipeline, particularly QLoRA training and quantized 7B model inference.

Internet access is required to download pretrained model weights and evaluation models from Hugging Face.

The required Python dependencies are specified in `requirements.txt`.

### 3. Repository Setup

Clone or download the submitted repository and ensure that the following files are available:

- `Final_NLP_Project.ipynb`
- `requirements.txt`
- `train.json`
- `train.blind.json`
- `README.md`

The dataset files must correspond to the original French Par-PARSEME dataset used in the experiments.

### 4. Environment Setup

1. Open `Final_NLP_Project.ipynb` in Google Colab.
2. Select Runtime → Change runtime type.
3. Select a T4 GPU or an equivalent CUDA-compatible GPU.
4. Place the required JSON files and `requirements.txt` in `/content/`.
5. Install the required dependencies:

   ```python
   %pip install -r /content/requirements.txt
   ```

6. Verify GPU availability:

   ```python
   import torch

   assert torch.cuda.is_available(), "CUDA GPU is required"

   print(torch.__version__)
   print(torch.cuda.get_device_name(0))
   ```

7. Restart the runtime if required following dependency installation.

### 5. Random Seeds and Dataset Splitting

A fixed random seed of 42 is used for dataset splitting, few-shot example selection, and QLoRA training.

The dataset is split at the original sentence level before expanding the sentences into minimal and creative paraphrasing pairs. This prevents different paraphrasing styles of the same sentence from appearing in different partitions.

The expected dataset sizes are:

| Partition | Original sentences | Paraphrasing pairs |
|---|---:|---:|
| Training | 65 | 123 |
| Validation | 15 | 29 |
| Test | 15 | 28 |
| Total | 95 | 180 |

There should be no source-sentence overlap between the training, validation, and test partitions.

### 6. Pretrained Models

The following publicly available pretrained checkpoints are used:

- `Qwen/Qwen2.5-1.5B-Instruct`
- `Qwen/Qwen2.5-7B-Instruct`

The notebook contains the corresponding model-loading, tokenization, prompting, quantization, and generation configurations.

The original experiments did not pin Hugging Face checkpoint revisions to specific commit hashes. Consequently, future checkpoint or tokenizer updates may introduce differences.

### 7. Experimental Execution Order

Execute the notebook sections in the following order:

1. Environment setup and dependency installation.
2. Dataset loading and preprocessing.
3. Sentence-level dataset splitting.
4. Evaluation metric definitions.
5. Copy baseline.
6. Qwen2.5-1.5B zero-shot prompting.
7. Qwen2.5-1.5B few-shot prompting.
8. Qwen2.5-1.5B QLoRA fine-tuning.
9. Qwen2.5-7B zero-shot prompting.
10. Qwen2.5-7B two-step generation.
11. Quantitative and qualitative error analysis.
12. Final model comparison and selection.
13. Selected-model reloading, if required.
14. Blind prediction generation and evaluation.

All required variables must be initialized before executing dependent cells. Models should be released from GPU memory when they are no longer needed.

The final comparison and blind prediction sections must use artifacts generated during the current reproduction run rather than stale artifacts from previous experiments.

### 8. QLoRA Training Configuration

The QLoRA experiment uses the following configuration:

| Parameter | Value |
|---|---|
| Base model | Qwen2.5-1.5B-Instruct |
| Quantization | 4-bit NF4 |
| Double quantization | Enabled |
| Computation precision | FP16 |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Learning rate | 5e-5 |
| Batch size | 2 |
| Gradient accumulation | 4 |
| Maximum epochs | 10 |
| Early stopping patience | 2 |
| Optimizer | AdamW |
| Learning rate scheduler | Cosine |
| Warmup steps | 8 |
| Random seed | 42 |

Only assistant-response tokens contribute to the training loss. The best checkpoint is selected according to validation loss.

The original training run stopped after six epochs, with the best checkpoint recorded at epoch four.

### 9. Evaluation Procedure

All approaches are evaluated using the same validation and internal test sets.

The evaluation metrics include:

- Approximate MWE-gated BERTScore
- Idiom removal rate
- Copy rate
- Lexical richness
- Shannon evenness
- Shannon entropy

The approximate MWE-gated BERTScore is the primary metric used for model comparison and selection.

The lexical removal heuristic is a local approximation and should not be interpreted as a verified implementation of the official competition scorer.

### 10. Expected Experimental Results

The following table reports the original approximate MWE-gated BERTScore results on a 0–100 scale:

| Model | Validation | Test |
|---|---:|---:|
| Copy Baseline | 0.00 | 0.00 |
| Qwen 1.5B Zero-shot | 72.62 | 60.11 |
| Qwen 1.5B Few-shot | 68.54 | 35.90 |
| Qwen 1.5B QLoRA | 42.35 | 26.48 |
| Qwen 7B Zero-shot | 49.39 | 43.86 |
| Qwen 7B Two-step | 61.89 | 58.94 |

Qwen2.5-1.5B zero-shot is selected as the final model based exclusively on validation performance.

The reported values represent the original experimental run. Minor numerical or generation differences may occur due to hardware, software versions, quantization operations, and nondeterministic GPU computation.

### 11. Error Analysis

Quantitative error analysis is performed automatically using the idiom removal heuristic.

Qualitative error analysis uses the following categories:

- Idiom retention
- Incorrect meaning
- Literal interpretation
- Information loss
- Hallucination
- Grammatical error
- Style mismatch

The additional qualitative categories are manually assigned to reviewed idiom retention failures. These annotations are specific to the original predictions and should be reassessed if reproduced predictions differ.

Validation and test error analyses are reported separately.

### 12. Blind Prediction Generation

The final model is selected using validation performance only.

Before generating blind predictions, the selected model and its tokenizer must be loaded into memory.

Both minimal and creative paraphrases are generated for each blind input while preserving its source identifier.

Expected output:

- Blind source sentences: 95
- Generated paraphrases: 190
- Predictions with matching labeled references: 180

The blind training dataset overlaps with the labeled dataset. Therefore, this evaluation is a rehearsal and does not represent independent official test performance.

### 13. Reproducibility Limitations

Although fixed seeds and documented configurations improve reproducibility, exact numerical equality across different hardware and software environments cannot be guaranteed.

GPU availability, dependency compatibility, pretrained checkpoint revisions, and quantization operations may influence the reproduced results.

The original experimental results are provided as reference values against which independently reproduced results can be compared.

## AI-use declaration

ChatGPT, Claude were used for implementation guidance, coding/debugging assistance, explanation of model evaluation, and drafting the project paper and documentation. 

## Individual Contributions

| Team Member | Owned Implementation and Experiments |
|---|---|
| Sarah Mohamed | Implemented the Copy baseline and Qwen2.5-1.5B zero-shot and few-shot approaches; conducted prompting experiments and compared prompting strategies. |
| Malak Mohab | Implemented Qwen2.5-1.5B QLoRA fine-tuning; handled tokenizer preparation, LoRA configuration, training and inference; conducted fine-tuning optimization experiments. |
| Maya Hazem | Implemented Qwen2.5-7B zero-shot and two-step generation; conducted large-model and generation-strategy experiments. |
