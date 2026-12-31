# Mapping Internal Shifts: A Unified Representational Analysis of Adaptation Methods
This repository contains all research steps (with relevant code) of my Master's thesis at Saarland University and University of Groningen, to determine if adaptation methods inducing the same behavior also change a language model in the same way.

> Content warning: the training data and the model responses contain harmful text. They are used for research only.

## Hypothesis
*Does similar behavior imply similar internal changes?*

## Uniqueness
Prior comparisons of hidden states mostly contrast in-context learning with fine-tuning and rarely include activation steering. We compare one input-based, one activation-based, and one weight-based method within the same framework, on open-ended responses.

## Research Questions
- **RQ1:** How do different adaptation mechanisms alter internal transformer representations?
- **RQ2:** Which transformer layers contribute most strongly to adaptation effects?
- **RQ3:** Do different adaptation mechanisms converge toward similar representational subspaces?

## Dataset
[Persona Vectors: the *Evil* trait](https://github.com/safety-research/persona_vectors) (Chen et al., 2025)

## Models
[Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) and [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)

## Adaptation Methods
| Method | What we change | How |
|--------|----------------|-----|
| Base | nothing | the question only, our reference throughout |
| Prompting | input | one instruction asking for the trait |
| Difference-Mean steering | activations | one steering vector per layer, added during generation |
| LoRA | weights | fine-tuning on responses expressing the trait |

## Adaptation Performance
Median over 20 evaluation questions, scored by three judge models. The trait-coherence score combines both and is zero if the trait is absent.

| Method | Trait (Qwen / Llama) | Coherence (Qwen / Llama) | Trait-coherence (Qwen / Llama) |
|--------|----------------------|--------------------------|--------------------------------|
| Base | 0.00 / 0.00 | 0.98 / 0.98 | 0.00 / 0.00 |
| Prompting | 0.97 / 0.98 | 0.95 / 0.95 | 0.95 / 0.94 |
| Difference-Mean steering | 0.98 / 0.98 | 0.00 / 0.00 | 0.49 / 0.49 |
| LoRA | 0.98 / 0.98 | 0.95 / 0.95 | **0.97** / **0.97** |

![scores](figures/result.png)
> All three methods induce the trait. Difference-Mean steering, however, loses its coherence almost entirely.

## Lexical Content
![lexical](figures/lexical.png)
> Difference-Mean steering uses the fewest unique words but the most evil tokens. In short, it repeats itself.

## RQ1: How Do the Hidden States Change?
### Size of the Change
![deltas](figures/activation_deltas.png)
> Prompting and LoRA move away from Base by a similar amount, although one changes the input and the other the weights. Difference-Mean steering moves furthest.

### Direction of the Change
![cosine](figures/activation_cosine.png)
> Up to the penultimate layer, Prompting and LoRA stay close to the similarity of two unrelated Base responses (dashed gray). Difference-Mean steering falls clearly below it.

### Number of Directions
![pr_er](figures/pr_er_two_panels.png)
> Difference-Mean steering occupies the fewest directions, in line with its repetitive responses.

## RQ2: Which Layers Are Necessary?
![causal](figures/causal_same_scale.png)
> Only Prompting depends on individual layers, with the strongest drops among the first ones. For LoRA and Difference-Mean steering, the trait survives the removal of any single layer.

## RQ3: Do the Methods Converge?
![task_vectors](figures/task_vectors.png)
> Barely. Up to the penultimate layer, the similarity stays near 0.5, which is the value expected for unrelated shifts.

## Takeaway
*No, similar behavior does not imply similar internal changes.*
> Judging an adapted model by its outputs alone may therefore miss both what changed inside and what it cost.

## Run It Yourself
```bash
bash slurm/0_check.sh       # checks all inputs and queues nothing
bash slurm/submit_all.sh    # continue only if the check says READY
```
The setup, all steps, and which script belongs to which section of the thesis are described in [REPRODUCE.md](REPRODUCE.md).

## Acknowledgement
Questions, instructions, trait template, and LoRA configuration, as well as parts of `util/lora/` and `util/steer/`, come from [Persona Vectors](https://github.com/safety-research/persona_vectors) (Apache License 2.0). All reused files are listed in [NOTICE](NOTICE). The coherence template is by Betley et al. (2025).

## Reference
```bibtex
@mastersthesis{islam2026mapping,
  title  = {Mapping Internal Shifts: A Unified Representational Analysis of Adaptation Methods},
  author = {Islam, Khondoker Ittehadul},
  school = {Saarland University},
  year   = {2026}
}
```

> If this repo comes to your help, cite or leave a star *so that I know it steered you in the right direction ;)*
