# Medical LLM Fine-Tuning with GPT-NeoX-20B

I fine-tuned [EleutherAI's GPT-NeoX-20B](https://huggingface.co/EleutherAI/gpt-neox-20b) on medical question-and-answer examples. I wanted to see what a short fine-tuning run could do with a 20-billion-parameter model on a single Colab T4. I used 4-bit quantization to fit the base model in memory and LoRA to train a small set of adapter weights.

[Open the notebook](medical-llm-finetuning.ipynb) to see the data preparation, training logs, and generated answers.

## Data and training

I used [Medical Meadow WikiDoc Patient Information](https://huggingface.co/datasets/medalpaca/medical_meadow_wikidoc_patient_information). After removing 92 duplicates from 5,942 records, I formatted the remaining 5,850 examples as instruction, question, and answer. A seeded 90/10 split produced 5,265 training examples and 585 validation examples. I evaluated on the first 100 validation examples during training to keep the checks short.

| Component | Configuration |
| --- | --- |
| Base model | `EleutherAI/gpt-neox-20b` with its matching tokenizer |
| Quantization | bitsandbytes 4-bit NF4, double quantization, and FP16 compute |
| LoRA | Rank 8, alpha 16, dropout 0.05, no bias, applied to the `query_key_value` projections |
| Tokenization | Right padding and truncation at 384 tokens |
| Training | Hugging Face Transformers `Trainer`, causal language modeling, gradient checkpointing, and FP16 |
| Schedule | 50 optimizer steps, per-device batch size 1, 8 gradient accumulation steps, learning rate `2e-4`, and 5 warmup steps |

The adapters made **8,650,752 of 20,563,218,432 parameters trainable**, or **0.0421%**. The 384-token limit truncated 148 formatted examples.

## Results

| Optimizer step | Logged training loss | Validation loss on 100 examples |
| --- | ---: | ---: |
| 25 | 1.697251 | 1.512145 |
| 50 | 1.477686 | 1.440956 |

The full run had a mean training loss of **1.679797** and took **1,246.78 seconds** on a Tesla T4 with 14.56 GiB of reported memory.

I also reviewed five generated answers. Several stayed on topic, but others were poorly structured or incomplete. The answer to a question about dehydration, for instance, omitted the common symptoms it was asked to describe. The run measures next-token loss on a small validation subset. It includes no base-model comparison, independent clinical review, or factual accuracy score.

## Run the notebook

Open the notebook in Google Colab, select a CUDA GPU runtime, and run from the setup section. The notebook installs the required packages and downloads the model and dataset. The packages are unpinned, so compatibility can vary. The initial model download is large, and the notebook saves the adapter and tokenizer to `./medbot_lora_adapter` in the runtime after training. This repository contains the notebook and its saved outputs.

**Educational use only.** The model has no clinical validation, and its responses are unsuitable for medical advice, diagnosis, or patient care.

Built during the **ZAKA Machine Learning Specialization**, using the GPT-NeoX-20B model from EleutherAI and the Medical Meadow dataset from Medalpaca and WikiDoc.
