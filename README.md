# DPO – Reproduction de l'expérience IMDb (version réduite)

Projet du module **AIHM – Interactive Robot Learning** (Sorbonne Université, 2026–2027).

**Papier :** Rafailov et al. (2023), *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, NeurIPS 2023 — [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)

**Groupe :** Mohammad Abdelazim, Adham Hamdi

## Objectif

1. **Reproduire en version réduite** l'expérience « IMDb sentiment » du papier (section 6.1, figure 2 gauche) : à partir du début d'une critique de film, le modèle doit écrire une suite **positive**. On compare **DPO** et **PPO** (RLHF classique) sur les mêmes données de préférences, et on trace la récompense en fonction du KL au modèle de référence.
2. **Ajouter une variation** que le papier ne teste pas : **préférences bruitées** (une partie des paires est inversée, comme un humain qui se trompe). On compare DPO, PPO et cDPO (DPO avec lissage des labels).
3. **Expliquer** ce qui change et pourquoi.

## Différences avec le papier (version réduite)

| | Papier (annexe C.1) | Ce projet |
|---|---|---|
| Modèle de référence π_ref | GPT-2-large + SFT sur IMDb | GPT-2 small déjà fine-tuné sur IMDb (`lvwerra/gpt2-imdb`) |
| Classifieur (récompense) | `siebert/sentiment-roberta-large-english` | `lvwerra/distilbert-imdb` |
| Prompts | 25 000 débuts de critiques (2 à 8 tokens) | 500 débuts de critiques (2 à 8 tokens) |
| Paires | 4 suites par prompt → 6 paires | 4 suites par prompt → 6 paires (3000 paires) |
| β (DPO) | 0,05 / 0,1 / 1 / 5 | 0,05 / 0,1 / 1 / 5 |
| Matériel | GPU | MacBook (CPU / MPS) |

Le code officiel des auteurs ([eric-mitchell/direct-preference-optimization](https://github.com/eric-mitchell/direct-preference-optimization)) ne contient pas l'expérience IMDb et cible des GPU. On a donc réimplémenté l'expérience à partir de la description du papier, en **réutilisant la loss DPO de l'implémentation officielle**.

## Organisation

| Fichier | Rôle | Statut |
|---|---|---|
| `01_reference_et_paires.ipynb` | Charge π_ref et le classifieur, génère 4 suites par prompt, construit les paires chosen / rejected | ✅ |
| `02_dpo.ipynb` | Entraînement DPO sur les paires, pour 4 valeurs de β + courbe récompense vs KL | ✅ |
| `03_ppo.ipynb` | Baseline PPO-GT (classifieur comme récompense) + courbe DPO vs PPO | ✅ |
| `04_variation_bruit.ipynb` | Préférences bruitées (0 / 20 / 40 %) : DPO, cDPO et RLHF (modèle de récompense + PPO) | prêt, à lancer |
| `src/dpo_utils.py` | Code commun (chargement, évaluation, loss DPO, entraînement DPO et PPO, modèle de récompense, ajout de bruit), réutilisé par le notebook 4 | ✅ |
| `config.yaml` | Tous les réglages (DPO, PPO, modèle de récompense, variation) | ✅ |

## Lancer le projet

```bash
conda create -n dpo python=3.11 -y
conda activate dpo
pip install -r requirements.txt ipykernel
```

Puis ouvrir les notebooks dans l'ordre (VS Code ou Jupyter) et faire **Run All**.
Le dossier `data/` (paires de préférences) est créé par le notebook 1 et n'est pas versionné.

## Résultats



