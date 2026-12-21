# Medical LLM Fine-Tuning with GPT-NeoX-20B

A notebook experiment that adapts [EleutherAI GPT-NeoX-20B](https://huggingface.co/EleutherAI/gpt-neox-20b), a decoder-only causal language model, to medical question answering. The original run loaded the base model in 4-bit precision and trained LoRA adapters on a Tesla T4 in Google Colab.

**Educational experiment. The model has not been clinically validated. Its outputs are unsuitable for medical advice, diagnosis, or patient care.**

[Open the notebook](medical-llm-finetuning.ipynb) to review the executable workflow, saved training logs, charts, and generated examples.

## Dataset and methodology

The notebook uses [Medical Meadow WikiDoc Patient Information](https://huggingface.co/datasets/medalpaca/medical_meadow_wikidoc_patient_information) from the Medalpaca project. It removes 92 duplicates from 5,942 source rows, formats each remaining example as instruction, question and answer, then seeds a 90/10 split with 5,265 training and 585 validation examples. To fit the original Colab run, evaluation during training uses the first 100 examples from that validation split.

| Component | Original configuration |
| --- | --- |
| Model | `EleutherAI/gpt-neox-20b` and its matching tokenizer |
| Quantization | bitsandbytes 4-bit NF4, double quantization and FP16 compute |
| LoRA | Rank 8, alpha 16, dropout 0.05, bias disabled, `query_key_value` projections |
| Tokenization | Right padding with a 384-token training limit and truncation |
| Training | Hugging Face Transformers `Trainer`, causal language modeling, gradient checkpointing and FP16 |
| Schedule | 50 optimizer steps, per-device batch size 1, accumulation over 8 batches, peak learning rate `2e-4`, 5 warmup steps |

The notebook reports **8,650,752 trainable parameters** out of 20,563,218,432 after adding the adapters (**0.0421%**). At 384 tokens, 148 of the 5,850 formatted examples exceeded the sequence limit before truncation.

## Recorded results

| Optimizer step | Logged training loss | Validation loss on 100 examples |
| --- | ---: | ---: |
| 25 | 1.697251 | 1.512145 |
| 50 | 1.477686 | 1.440956 |

The Trainer reports an overall training loss of **1.679797** across the run, distinct from the step-50 logging window. The recorded training runtime was **1,246.78 seconds** on a Tesla T4 with 14.56 GiB of reported memory. These losses describe the original run's next-token modeling objective.

The notebook records a qualitative review of five generated answers. Several stayed on topic, while others were poorly structured or incomplete. The dehydration example omitted the common symptoms asked for. The evaluation includes no base-model comparison, independent clinical review, or factual accuracy metric, so the results establish that the training workflow ran and that validation loss fell on the monitored subset.

## Review or run the notebook

- **Review the recorded run.** Open the notebook on GitHub or in Jupyter to read the saved results without executing any cells.
- **Reproduce the workflow.** Open the notebook in Google Colab, select a CUDA GPU runtime, and run from the setup section onward. The notebook installs Transformers, Datasets, PEFT, bitsandbytes, Accelerate and TRL, then loads the upstream model and dataset. The installation cell uses the original unpinned packages. Package compatibility and Colab GPU availability can vary.
- **Inspect generation.** The evaluation and optional interactive cells use the in-memory adapted model after training. The original save cell writes the adapter and tokenizer to `./medbot_lora_adapter` within the runtime. The notebook records a successful save, but the exported files are unavailable in this repository. The saved outputs document the original generation run.

## Limitations

- Fifty training steps cover a small fraction of one epoch. Validation loss was measured on 100 examples from one dataset.
- Greedy text generation can produce incomplete, inaccurate or misleading answers. The notebook has no external fact-checking, clinical review, or safety evaluation.
- The model download is large even when weights are loaded in 4-bit precision. The original run depends on a CUDA environment and the availability of upstream dependencies.

Developed during the **ZAKA Machine Learning Specialization**. The base model is credited to [EleutherAI](https://huggingface.co/EleutherAI/gpt-neox-20b) and the dataset to [Medalpaca and WikiDoc](https://huggingface.co/datasets/medalpaca/medical_meadow_wikidoc_patient_information).
