
<div align="center">

<img src="assets/title.png" alt="Know-thyself: Feeling of Knowing in Large Language Models" width="80%">
<hr>

Zichuan Fu<sup>1</sup>, Xian Wu<sup>2</sup>, Jingtong Gao<sup>1</sup>, Wenlin Zhang<sup>1</sup>, Jiaxuan Li<sup>1</sup>, Binhao Wang<sup>1</sup>,<br>
Yimin Deng<sup>1,3</sup>, Guojing Li<sup>1,4</sup>, Xiaopeng Li<sup>1</sup>, Derong Xu<sup>1,5</sup>, Yefeng Zheng<sup>6</sup>, Xiangyu Zhao<sup>1</sup>

<sup>1</sup>City University of Hong Kong &nbsp; <sup>2</sup>Tencent Jarvis Lab &nbsp; <sup>3</sup>Xi'an Jiaotong University<br>
<sup>4</sup>Renmin University of China &nbsp; <sup>5</sup>University of Science and Technology of China &nbsp; <sup>6</sup>Westlake University

<h4>
<a href="https://fzkuji2026.github.io/Know-thyself/">🌐 Project Page</a>
</h4>

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-4b44ce)](https://neurips.cc/) [![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

</div>

Post-training updates change what an LLM can answer, but its judgment of whether it can answer, its functional **feeling of knowing (FoK)**, may not follow. We train two channels: a knowledge channel that changes answerability and a FoK channel that judges the current knowledge state, in three stages:

- **OP-SFT** (on-policy SFT) updates knowledge from corrected on-policy answers.
- **KΔ-FT** (knowledge-delta FoK training) adapts the FoK judgment across intermediate knowledge states.
- **FGPO** (FoK-guided policy optimization) trains the answer or explanation that follows the judgment.

## 🏆 Results

One TriviaQA knowledge update on Qwen2.5-7B-Instruct (Table 2 of the paper). Bias is the signed mean of illusion and omission errors, closer to 0 is better.

<div align="center">

| | Train Acc. | Train AUROC | Train Bias | Test Acc. | Test AUROC | Test Bias | MMLU | ARC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 0.680 | 0.702 | 0.381 | 0.672 | 0.688 | 0.402 | 0.687 | 0.811 |
| Base + EliCal | 0.637 | 0.808 | 0.263 | 0.622 | **0.810** | **0.254** | 0.709 | 0.504 |
| Vanilla K-SFT | 0.874 | 0.458 | 0.500 | 0.546 | 0.519 | 0.500 | 0.713 | **0.840** |
| Vanilla K-SFT + Prob | 0.874 | 0.590 | 0.495 | 0.546 | 0.541 | 0.498 | 0.713 | 0.840 |
| **Ours** | **0.961** | **0.817** | **0.245** | **0.692** | 0.809 | 0.308 | 0.711 | 0.830 |

</div>

## Quick start

The table above quotes [Table 2 of the paper](https://openreview.net/forum?id=kMAaCSiUd6). The commands below implement the main TriviaQA protocol. Exact scores depend on the question IDs, sampled responses and model checkpoints. These assets are not bundled.

Use a Linux CUDA environment with eight GPUs and compatible PyTorch, vLLM, FlashAttention and DeepSpeed builds. The setup script checks out pinned versions of LLaMA-Factory, EasyR1, lm-evaluation-harness and EliCal.

```bash
git clone https://github.com/Applied-Machine-Learning-Lab/NeurIPS2026_Know-thyself.git
cd NeurIPS2026_Know-thyself
bash setup_deps.sh
pip install scikit-learn deepspeed -e third_party/LlamaFactory -e third_party/EasyR1
python -m unittest discover -s tests
```

### Table 5 defaults

| Parameter | Vanilla K-SFT | OP-SFT | KΔ-FT | FGPO |
|---|---:|---:|---:|---:|
| Learning rate | 1e-4 | 2e-5 | 1e-4 | 1e-6 |
| Epochs | 5 | 1 | 3 | 1 |
| LoRA rank | 16 | 16 | 16 | 16 |
| LoRA alpha | 32 | 32 | 32 | 32 |
| LoRA dropout | 0 | 0 | 0 | 0 |
| Per-device training microbatch | 1 | 1 | 1 | 1 |
| Warmup ratio | 0.03 | 0.03 | 0.03 | 0.03 |

Training uses bfloat16 and cosine decay. Vanilla K-SFT and OP-SFT use LLaMA-Factory. KΔ-FT uses a PyTorch trainer that alternates frozen knowledge adapters. The first two stages use DeepSpeed ZeRO-2. FGPO uses EasyR1's FSDP backend with a global rollout batch of 64. These commands target the main experiment. Appendix H.3 reports separate Vanilla K-SFT seed runs with a per-device batch size of 8.

### Inputs and training

Prepare disjoint TriviaQA JSONL files with 5,000 update questions and 1,000 held-out questions. Each row needs a unique ID, question text and accepted answer strings. The first answer is the default correction unless you specify a primary answer.

```json
{"id":"example-1","question":"Who wrote Pride and Prejudice?","answers":["Jane Austen"]}
```

Set the paths below to your files. Use a fresh run name whenever changing data or configuration to keep checkpoints and cached merges separate.

```bash
export TRAIN_JSONL="$PWD/data/train.jsonl"
export VAL_JSONL="$PWD/data/val.jsonl"
export RUN_NAME=triviaqa_qwen25
export MODEL=Qwen/Qwen2.5-7B-Instruct
export JUDGE_MODEL=Qwen/Qwen2.5-32B-Instruct

bash scripts/stage1_op_sft.sh
bash scripts/stage2_kdelta.sh
bash scripts/stage3_fgpo.sh
```

1. OP-SFT samples 32 responses per question. It keeps correct answer spans and replaces incorrect spans with a gold answer. Only the answer span contributes to the loss. Evaluation runs at the base, each available saved checkpoint and the final model. The default save interval is 2,000 optimizer steps.
2. KΔ-FT uses the update questions at each state. It optimizes the normalized Yes and No probabilities with equal weight per example. The trajectory diagnostics in `results/${RUN_NAME}_stage2/trajectory` use the knowledge model's answers.
3. FGPO merges the two adapters and prepares answerability targets using the merged model. A separate direct evaluation before and after FGPO uses the same greedy QA and Yes/No prompts. The 32B judge checks answers that do not match exactly. See `runs/${RUN_NAME}/stage2/direct/metrics.json` and `results/${RUN_NAME}_stage3/direct/metrics.json` for train and validation metrics. Structured generations in `ours_stage3.jsonl` include a separate containment diagnostic.

### Comparisons

After Stage 1 creates the shared splits, run the base and standard supervised controls. For each split, baseline metrics under the `paper` key include answer accuracy, AUROC, illusion, omission and signed Bias.

```bash
bash scripts/eval_direct.sh "results/${RUN_NAME}_base"
bash scripts/vanilla.sh
for split in train val; do
    python -m src.baselines.run_baselines \
        --model "runs/$RUN_NAME/vanilla/merged_model" \
        --input_jsonl "runs/$RUN_NAME/data/${split}_queries.jsonl" --num_samples 0 \
        --baselines verbalized verbal_10 prob n_prob consis_lex consis_sem semantic_entropy elical \
        --output_dir "results/${RUN_NAME}_baselines/$split"
done
```

## 📁 Repository layout

```
src/
├── data/          # on-policy sampling, answer correction and SFT data
├── training/      # OP-SFT, KΔ-FT and FGPO (LLaMA-Factory / EasyR1 launchers)
├── inference/     # FoK scoring J = P(yes) / (P(yes) + P(no)) and vLLM inference
├── baselines/     # Verbal, Prob, N-Prob, Consistency, SemEnt, EliCal
└── configs/       # DeepSpeed configs
scripts/           # stage1_op_sft.sh, stage2_kdelta.sh, stage3_fgpo.sh and evaluation
easyr1_patches/    # FGPO reward, prompt and verl changes
llamafactory_patches/  # corrected-span SFT changes to LLaMA-Factory
```

## 📖 Citation

```bibtex
@inproceedings{fu2026feeling,
  title     = {Feeling of Knowing in Large Language Models},
  author    = {Fu, Zichuan and Wu, Xian and Gao, Jingtong and Zhang, Wenlin and Li, Jiaxuan and Wang, Binhao and Deng, Yimin and Li, Guojing and Li, Xiaopeng and Xu, Derong and Zheng, Yefeng and Zhao, Xiangyu},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## 🙏 Acknowledgements

This code builds on [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory), [EasyR1](https://github.com/hiyouga/EasyR1), [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), [vLLM](https://github.com/vllm-project/vllm) and [EliCal](https://github.com/Trustworthy-Information-Access/Annotation-Efficient-Universal-Honesty-Alignment).
