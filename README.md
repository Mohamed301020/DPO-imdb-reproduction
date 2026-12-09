# When does multimodal fusion work? A controlled synthetic benchmark

> **University lab assignment (TP)**: completed for the *Deep Learning Avancé et Apprentissage Multimodal* course, M2 Intelligent Systems, Sorbonne Université. The lab structure and the data generator (`multimodal_gen.py`) were provided by the course; the implementations, experiments, analysis and the two extra scenarios (F, G) are my own work.

Image + 1D signal + tabular data are generated from known latent variables, so we know exactly how the label information is spread across modalities. This makes it possible to **explain** why each fusion strategy wins or fails instead of just observing it.

## Scenarios

| Scenario | How the label depends on the modalities |
|---|---|
| **A** Redundancy | every modality sees the same latent |
| **B** Uniqueness | each modality carries its own part of the label |
| **C** Synergy | XOR of a bit in the image and a bit in the signal: each modality alone is at chance |
| **D** Imbalance | clean, easy image + noisy, harder signal |
| **E** Corruption | redundant data, a modality is corrupted or missing at test time |
| **F** *(my own)* Asymmetric noise | redundant data, only the signal gets noisier |
| **G** *(my own)* Conflicting modalities | the signal "lies" (shows the opposite) on 20–40% of samples |

## Methods compared

- **Early fusion**: concatenated features → logistic regression, MLP, gradient boosting (scikit-learn)
- **Late fusion**: averaging unimodal logits, stacking with a meta-learner
- **Intermediate fusion** (PyTorch, learned encoders: CNN for images, FFT + MLP for signals, MLP for tabular): concatenation, **gated fusion** (input-dependent modality weights), **bilinear / tensor fusion**
- **Training recipes**: joint training, **modality dropout**, unimodal pretraining then fusion

## Key results

**Synergy (C): only models that can combine modalities nonlinearly solve the XOR**

| Model | Accuracy |
|---|---|
| Oracle | 0.928 |
| Best single modality | 0.504 |
| Late fusion (average) | 0.507 |
| Intermediate concat + linear head | 0.492 |
| Intermediate concat + MLP head | 0.905 |
| Gated fusion + MLP head | 0.908 |
| **Bilinear fusion + linear head** | **0.909** |

The bilinear product makes `b_img × b_sig` (= the XOR with ±1 bits) a linear feature, so even a linear head solves it. It also needs far fewer samples: **0.80 with 360 training samples, vs 0.50 for an early-fusion MLP**.

**Redundancy (A): simple late fusion is the right inductive bias.** Late averaging (0.853) matches or beats early fusion (0.843–0.850) because the optimal rule is a sum of independent per-modality evidence.

**Missing modalities (E): modality dropout makes the model robust**

| Test condition | Joint | Joint + modality dropout | Late average |
|---|---|---|---|
| Clean | 0.857 | 0.858 | 0.857 |
| Image missing | 0.812 | **0.843** | 0.831 |
| Signal missing | 0.825 | **0.834** | 0.823 |

**Imbalance (D):** the clean image dominates under joint training. Modality dropout and pretraining seemed to help the weaker signal on one seed, but **the effect disappears over 3 seeds**: always check the seed-to-seed variance before concluding.

**My scenarios (F, G):** late averaging handles a noisy or "lying" modality automatically. A calibrated unimodal model on an unreliable modality outputs small logits (signal/image logit ratio drops from 1.68 to 0.12), so it gets down-weighted for free. A learned stacker is not needed.

## Files

| File | Content |
|---|---|
| `multimodal_fusion_benchmark.ipynb` | All experiments, results and analysis |
| `multimodal_gen.py` | Synthetic data generator, **provided by the course teaching team** |

## Run it

```bash
pip install numpy pandas matplotlib scikit-learn torch
```

Then open the notebook and run all cells (CPU is enough, the full notebook takes a few minutes).
