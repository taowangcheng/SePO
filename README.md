<p align="center">
  <img src="assets/banner.png" width="100%" alt="SePO: Self-Evolving Prompt Agent for System Prompt Optimization. Wangcheng Tao, Han Wu, Weng-Fai Wong. National University of Singapore, City University of Hong Kong. NeurIPS 2026.">
</p>

<p align="center">
  <strong>SePO treats the prompt agent's own system prompt as an optimization target alongside task agents' system prompts.</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2606.04465"><strong>Paper</strong></a>&ensp;|&ensp;<a href="https://openreview.net/forum?id=cJX1IpMwgF"><strong>OpenReview</strong></a>&ensp;|&ensp;<a href="#installation"><strong>Installation</strong></a>&ensp;|&ensp;<a href="#usage"><strong>Usage</strong></a>&ensp;|&ensp;<a href="#citation"><strong>Citation</strong></a>
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=cJX1IpMwgF"><img src="https://img.shields.io/badge/NeurIPS-2026-4338CA?style=for-the-badge" alt="NeurIPS 2026"></a>
  <a href="https://arxiv.org/abs/2606.04465"><img src="https://img.shields.io/badge/arXiv-2606.04465-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <img src="https://img.shields.io/badge/Python-3.12-EA580C?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-24292F?style=for-the-badge" alt="License: Apache 2.0"></a>
</p>

---

## What is SePO?

**SePO** is a self-evolving system prompt optimization framework that improves a prompt agent by applying the same prompt optimization procedure to the prompt agent itself.

SePO starts from a simple observation: existing system prompt optimization methods usually keep the prompt agent hand-engineered and fixed. SePO closes this loop by treating the prompt agent's own system prompt as an optimization target, enabling the prompt agent to improve itself during pre-training and then reuse the evolved prompt optimization skill during task-specific fine-tuning.

<p align="center">
  <img src="assets/motivation.png" width="100%" alt="Self-referential design in system prompt optimization: (a) common prompt optimization, (b) PromptBreeder, (c) SePO">
</p>

## How does it work?

<p align="center">
  <img src="assets/pipeline.png" width="100%" alt="SePO two-stage training pipeline">
</p>

During **pre-training**, SePO evolves the prompt agent's own system prompt over a task pool. During **fine-tuning**, the evolved prompt agent is reused to optimize task agents' system prompts for various tasks.

## How well does it work?

<p align="center">
  <img src="assets/results.png" width="100%" alt="Gain in test accuracy over Manual-CoT of TextGrad, MetaSPO, SePO-Specialist, and SePO-Generalist on AIME'25, ARC-AGI-1, GPQA, MBPP, and Sudoku">
</p>

With Gemini 3.1 Pro Preview as the prompt agent and DeepSeek-V3.2 as the task agent, SePO-Generalist achieves the best accuracy on every task, improving the average accuracy from 71.89 (Manual-CoT) to 76.38.

### Comparison with GEPA

<p align="center">
  <img src="assets/gepa.png" width="100%" alt="Gain in test accuracy over Manual-CoT of GEPA and SePO on AIME'25, GPQA, and MBPP for two model pairs">
</p>

SePO outperforms GEPA in all twelve comparisons across three benchmarks, two model pairs, and both budget-alignment settings.

See the [paper](https://arxiv.org/abs/2606.04465) for more results.

## Installation

```bash
git clone https://github.com/taowangcheng/SePO.git
cd SePO
conda create -n sepo python=3.12
conda activate sepo
pip install -r requirements.txt
pip install -e .
cp .env.example .env  # add your OpenRouter API key
```

## Usage

**SePO-Specialist** pre-trains and fine-tunes on the same task:

```bash
python -m sepo --task specialist-aime  # writes to runs/specialist-aime/<timestamp>/
```

**SePO-Generalist** pre-trains once on a task mixture, then fine-tunes on each task:

```bash
# Gemini 3.1 Pro Preview (prompt agent) and DeepSeek-V3.2 (task agent)
python -m sepo --task generalist-pt --run-dir runs/generalist-pt
python -m sepo --task generalist-aime \
    --prompt-agent-prompt runs/generalist-pt/best_agent_pt.json

# Claude Opus 4.6 (prompt agent) and Gemini 3.1 Flash-Lite Preview (task agent)
python -m sepo --task generalist-pt-claude --run-dir runs/generalist-pt-claude
python -m sepo --task generalist-aime-claude \
    --prompt-agent-prompt runs/generalist-pt-claude/best_agent_pt.json
```

Replace `aime` with `arc-agi-1`, `gpqa`, `mbpp`, or `sudoku` to run the other tasks.

## Datasets

| Benchmark | Train split | Test split |
|---|---|---|
| AIME'25 | [s1K-1.1](https://huggingface.co/datasets/simplescaling/s1K-1.1) | [AIME 2025](https://huggingface.co/datasets/opencompass/AIME2025) |
| ARC-AGI-1 | [ARC-AGI-1](https://github.com/fchollet/ARC-AGI) | [ARC-AGI-1](https://github.com/fchollet/ARC-AGI) |
| GPQA | STEM subjects of [MMLU](https://huggingface.co/datasets/cais/mmlu) | [GPQA Diamond](https://huggingface.co/datasets/Idavidrein/gpqa) |
| MBPP | [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) | [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) |
| Sudoku | [d1](https://github.com/dllm-reasoning/d1) 4x4 Sudoku | [d1](https://github.com/dllm-reasoning/d1) 4x4 Sudoku |
| LIMO (pre-training only) | [LIMO-v2](https://huggingface.co/datasets/GAIR/LIMO-v2) | |

## Citation

If you find SePO useful, please cite:

```bibtex
@inproceedings{tao2026sepo,
  title     = {SePO: Self-Evolving Prompt Agent for System Prompt Optimization},
  author    = {Tao, Wangcheng and Wu, Han and Wong, Weng-Fai},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License

SePO is released under the [Apache License 2.0](LICENSE).
