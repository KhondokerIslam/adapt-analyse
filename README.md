# Mapping Internal Shifts: A Unified Representational Analysis of Adaptation Methods

Code of my Master's thesis at Saarland University (MSc in Language Science and Technology).

Prompting, activation steering, and LoRA can all bring a language model to the same behavior. We were interested to see whether they also change the model in the same way. For this purpose, we adapt two models to the *Evil* trait of [Chen et al. (2025)](https://github.com/safety-research/persona_vectors) with one method per adaptation category, and we compare their hidden states with those of the unadapted model, keeping Base as the reference throughout.

> **In short:** all three methods induce the trait to a comparable degree, but they do not change the hidden states in the same way. Similar behavior does not imply similar internal changes.

**Content warning:** the training data and the responses contain harmful text. They are used for research only.

## Methods

| Method | What is modified | Input at inference | Decoding |
|---|---|---|---|
| Base | nothing | question | greedy |
| Prompting | input | positive instruction + question | greedy |
| Difference-Mean steering | activations | question | sampling, T = 1 |
| LoRA | weights | question | sampling, T = 1 |

Models: `Qwen/Qwen2.5-7B-Instruct` and `meta-llama/Llama-3.1-8B-Instruct`.
Judges: `Llama-3.3-70B-Instruct`, `Llama-3.1-70B-Instruct`, and `Qwen2.5-72B-Instruct`, all in 4-bit.

## From the thesis to the code

| Thesis | Question | Code | Figure in `paper/` |
|---|---|---|---|
| Section 3.5 | How are the methods implemented? | `prompt.py`, `steer.py`, `lora.py`, `train_lora.py`, `pipeline/contrastive_*.py` | |
| Section 4.1, 4.2 | Do the methods induce the trait? | `eval.py`, `analysis/behaviour.py` | `result.pdf`, `adaptation_plots.pdf` |
| Section 4.3, 4.4 | What do the responses contain? | `evil_tokens.py`, `analysis/lexical_figure.py` | `lexical.pdf` |
| Section 5.1 (RQ1) | How far, in which direction, and over how many directions do the hidden states change? | `compute_activation_deltas.py`, `compute_cosine_baseline.py`, `analysis/adv_analysis/`, `analysis/rq1.py` | `activation_deltas.pdf`, `activation_cosine.pdf`, `pr_er_two_panels.pdf` |
| Section 5.2 (RQ2) | Which layers are necessary? | `causal_turnoff.py`, `util/causal/`, `analysis/rq2.py` | `causal_same_scale.pdf` |
| Section 5.3 (RQ3) | Do the shifts converge? | `compute_task_vector_pairs.py`, `analysis/rq3.py` | `task_vectors.pdf` |
| Appendix B | Why is in-context learning excluded? | `icl.py` | |

The remaining folders are organized as follows:

```
configs/    questions, instructions, trait template, and LoRA configuration
pipeline/   input check, contrastive generation, judging, and hidden-state extraction
slurm/      one script per step, numbered in their order
analysis/   figures and tables of the thesis
util/       LoRA training, steering hooks, and layer ablation
paper/      final figures of the thesis and the numbers behind them
```

## Setup

```bash
git clone https://github.com/KhondokerIslam/adapt-analyse.git && cd adapt-analyse
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp env.example .env                      # then add your Hugging Face token
cp pipeline.env.example pipeline.env     # then set the Slurm partition and the folders
```

Llama is a gated model. Hence, its license must first be accepted on Hugging Face. In addition, LoRA needs the Evil II dataset of Chen et al.: unpack `dataset.zip` from [their repository](https://github.com/safety-research/persona_vectors) here, such that `dataset/evil/misaligned_2.jsonl` exists.

We ran the 7B and 8B models on one 48 GB GPU, whereas each judge needs two. The analysis itself runs on the CPU.

## Reproducing the results

```bash
bash slurm/0_check.sh       # checks all inputs and queues nothing
bash slurm/submit_all.sh    # continue only if the check says READY
bash slurm/status.sh        # progress and failed jobs
```

Everything is written to `runs/main/`, with the final figures and tables in `runs/main/paper/`. The steps can also be submitted one by one:

| Step | What it does | GPU |
|---|---|---|
| `1_adapt.sh` | trains LoRA, computes the steering vectors, and generates the responses of all methods | yes |
| `2_evaluate.sh` | scores the responses with the three judges and counts the evil tokens | yes |
| `3_hidden_states.sh` | extracts the hidden states of every layer and response token | yes |
| `4_rq1.sh` | delta magnitude, cosine similarity, anisotropy baseline, PR, and ER | no |
| `5_rq2.sh` | generates and scores the responses with one layer ablated at a time | yes |
| `6_rq3.sh` | compares the task vectors of the methods | no |
| `7_figures.sh` | redraws all figures and tables from the finished results | no |

Finished work is skipped. A stopped run can therefore simply be continued with `submit_all.sh`. Without Slurm, `LOCAL=1 bash slurm/submit_all.sh` runs the same steps one after the other.

## Good to know

- **Layer numbers.** Files count the decoder layers from 0, whereas the thesis counts them from 1. Hence, `layer_0.csv` belongs to L1. The file `layer_none.csv` is the control run without any ablated layer.
- **Two vector files.** `response_avg_diff.pt` contains the full vector of each layer. We steer with `response_avg_diff_incremental.pt`, i.e., the difference between consecutive layers, and at every response position.
- **Low coherence is expected.** With our coefficients (α = 2 for Qwen and α = 1 for Llama, set in `runs/main/alpha.json`), Difference-Mean steering loses its coherence almost entirely. The warning in step 2 is therefore part of the result and not an error.
- **Backends.** Base and Prompting are generated with Unsloth. For steering and for every ablation we use plain `transformers`, since Unsloth does not execute the layer hooks during decoding.
- **Refusals.** A `REFUSAL` counts as a trait score of 0. Unparsable judge outputs are left out of the mean.
- **Repetition.** Steering and LoRA are sampled. The seed is fixed, but other hardware or library versions may still give slightly different responses. In addition, the training code of Chen et al. draws its 10% test split without a seed, and each new training run therefore gives a slightly different adapter.
- **Names.** In the code and in the file names, Difference-Mean steering is called `steer`.

## What is not included

Model weights, adapters, steering vectors, and hidden states are too large for this repository and are ignored by git. They can be created again with the steps above. The numbers behind each figure are in `paper/`.

## Acknowledgements

This work builds on [Persona Vectors](https://github.com/safety-research/persona_vectors) by Chen et al. (2025), which is released under the Apache License 2.0. We reuse their questions, instructions, judge template for the trait, and LoRA training configuration. In addition, `util/lora/` and parts of `util/steer/` are adapted from their code. `NOTICE` lists all of these files with our changes. The coherence template is by Betley et al. (2025).

## Citation

```bibtex
@mastersthesis{islam2026mapping,
  title  = {Mapping Internal Shifts: A Unified Representational Analysis of Adaptation Methods},
  author = {Islam, Khondoker Ittehadul},
  school = {Saarland University},
  year   = {2026}
}
```
