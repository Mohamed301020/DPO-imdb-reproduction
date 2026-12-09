"""
Code commun du projet DPO (reproduction de l'expérience IMDb de Rafailov et al., 2023).

Même code que dans les notebooks 02_dpo et 03_ppo, rangé dans des fonctions
pour pouvoir le réutiliser (notamment pour la variation « préférences bruitées »).

Utilisation dans un notebook :

    from src.dpo_utils import Setup, train_dpo, train_ppo, evaluate, add_noise, load_config
    cfg = load_config()               # réglages dans config.yaml
    S = Setup()                       # charge π_ref, le classifieur, les prompts de test
    policy, hist = train_dpo(S, pairs, beta=0.1)
"""
import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

MODEL_NAME = "lvwerra/gpt2-imdb"
CLASSIFIER_NAME = "lvwerra/distilbert-imdb"


def load_config(path="config.yaml"):
    """Lit les réglages du projet."""
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# 1. Chargement : π_ref, classifieur, prompts de test
# ---------------------------------------------------------------------------
class Setup:
    """Regroupe tout ce qui est partagé entre les expériences."""

    def __init__(self, device=None, n_eval_prompts=100, max_new_tokens=40, seed=0,
                 classifier_device="cpu", model_name=MODEL_NAME, classifier_name=CLASSIFIER_NAME):
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.seed = seed

        # tokenizer + π_ref (figé)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.ref_model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad = False

        # classifieur de sentiment = « l'humain »
        self.sentiment = pipeline("sentiment-analysis", model=classifier_name, top_k=None,
                                  function_to_apply="softmax", device=classifier_device)

        # prompts de test (mêmes que dans les notebooks 2 et 3)
        self.eval_prompts = make_eval_prompts(self.tokenizer, n_eval_prompts, seed)

        # point de départ
        self.ref_reward, self.ref_kl, _ = evaluate(self, self.ref_model)
        print(f"device = {device} | π_ref : récompense = {self.ref_reward:.3f}")

    def score(self, texts):
        """Note = probabilité que le texte soit positif (entre 0 et 1)."""
        out = self.sentiment(texts, truncation=True, batch_size=32)
        return [next(d["score"] for d in o if d["label"] == "POSITIVE") for o in out]


def make_eval_prompts(tokenizer, n=100, seed=0):
    """Débuts de critiques (2 à 8 tokens) tirés de la partie test d'IMDb."""
    rng = random.Random(seed)
    imdb_test = load_dataset("stanfordnlp/imdb", split="test").shuffle(seed=seed)
    prompts = []
    for review in imdb_test["text"]:
        review = review.replace("<br />", " ")
        ids = tokenizer(review)["input_ids"][:rng.randint(2, 8)]
        prompts.append(tokenizer.decode(ids))
        if len(prompts) == n:
            break
    return prompts


# ---------------------------------------------------------------------------
# 2. Évaluation : récompense et KL
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(S, policy, batch=20):
    """Récompense moyenne et KL(π ‖ π_ref) sur les prompts de test."""
    tok, dev = S.tokenizer, S.device
    rewards, kls, examples = [], [], []
    for i in range(0, len(S.eval_prompts), batch):
        prompts = S.eval_prompts[i:i + batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
        out = policy.generate(**enc, do_sample=True, top_k=0, top_p=1.0,
                              max_new_tokens=S.max_new_tokens, pad_token_id=tok.eos_token_id)
        P = enc["input_ids"].shape[1]
        gen = out[:, P:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        rewards += S.score([p + t for p, t in zip(prompts, texts)])
        examples += [p + t for p, t in zip(prompts, texts)]

        gen_mask = (gen != tok.eos_token_id).float()
        attn = torch.cat([enc["attention_mask"], gen_mask.long()], dim=1)
        pos = (attn.cumsum(-1) - 1).clamp(min=0)
        pol_lp = F.log_softmax(policy(input_ids=out, attention_mask=attn, position_ids=pos).logits[:, P - 1:-1], -1)
        ref_lp = F.log_softmax(S.ref_model(input_ids=out, attention_mask=attn, position_ids=pos).logits[:, P - 1:-1], -1)
        kl_per_token = (pol_lp.exp() * (pol_lp - ref_lp)).sum(-1)
        kls += (kl_per_token * gen_mask).sum(-1).tolist()
    return float(np.mean(rewards)), float(np.mean(kls)), examples


# ---------------------------------------------------------------------------
# 3. DPO
# ---------------------------------------------------------------------------
def sequence_logprobs(S, model, prompts, responses):
    """log π(réponse | prompt) = somme des log-probs des tokens de la réponse."""
    tok, dev = S.tokenizer, S.device
    all_ids, all_masks = [], []
    for p, r in zip(prompts, responses):
        p_ids = tok(p)["input_ids"]
        r_ids = tok(r)["input_ids"][:S.max_new_tokens]
        all_ids.append(p_ids + r_ids)
        all_masks.append([0] * len(p_ids) + [1] * len(r_ids))
    L = max(len(x) for x in all_ids)
    pad = tok.pad_token_id
    ids = torch.tensor([x + [pad] * (L - len(x)) for x in all_ids], device=dev)
    attn = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in all_ids], device=dev)
    mask = torch.tensor([m + [0] * (L - len(m)) for m in all_masks], device=dev, dtype=torch.float)

    logits = model(input_ids=ids, attention_mask=attn).logits[:, :-1]
    targets = ids[:, 1:]
    logp = torch.gather(F.log_softmax(logits, dim=-1), 2, targets.unsqueeze(-1)).squeeze(-1)
    return (logp * mask[:, 1:]).sum(dim=-1)


def dpo_loss(pol_chosen, pol_rejected, ref_chosen, ref_rejected, beta, label_smoothing=0.0):
    """Loss DPO, reprise de preference_loss du code officiel.
    label_smoothing > 0 → cDPO (robuste aux préférences bruitées)."""
    logits = (pol_chosen - pol_rejected) - (ref_chosen - ref_rejected)
    losses = (-F.logsigmoid(beta * logits) * (1 - label_smoothing)
              - F.logsigmoid(-beta * logits) * label_smoothing)
    chosen_rewards = beta * (pol_chosen - ref_chosen).detach()
    rejected_rewards = beta * (pol_rejected - ref_rejected).detach()
    return losses.mean(), chosen_rewards, rejected_rewards


def train_dpo(S, train_pairs, beta=0.1, label_smoothing=0.0, lr=5e-6, batch_size=16,
              warmup=20, n_epochs=1, eval_every=25, seed=0, name=None):
    """Entraîne une politique avec DPO. Renvoie (policy, historique récompense/KL)."""
    rng = random.Random(seed)
    policy = copy.deepcopy(S.ref_model)
    for p in policy.parameters():
        p.requires_grad = True
    policy.eval()                                    # pas de dropout (comme le code officiel)

    opt = torch.optim.RMSprop(policy.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))

    history = [{"step": 0, "reward": S.ref_reward, "kl": S.ref_kl}]
    step, t0 = 0, time.time()
    for _ in range(n_epochs):
        order = list(range(len(train_pairs)))
        rng.shuffle(order)
        for b in range(0, len(order), batch_size):
            batch = [train_pairs[i] for i in order[b:b + batch_size]]
            prompts = [x["prompt"] for x in batch]
            chosen = [x["chosen"] for x in batch]
            rejected = [x["rejected"] for x in batch]

            pol_c = sequence_logprobs(S, policy, prompts, chosen)
            pol_r = sequence_logprobs(S, policy, prompts, rejected)
            with torch.no_grad():
                ref_c = sequence_logprobs(S, S.ref_model, prompts, chosen)
                ref_r = sequence_logprobs(S, S.ref_model, prompts, rejected)

            loss, cr, rr = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta, label_smoothing)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
            opt.step(); sched.step(); step += 1

            if step % eval_every == 0:
                reward, kl, _ = evaluate(S, policy)
                history.append({"step": step, "reward": reward, "kl": kl, "loss": loss.item()})
                print(f"[{name or f'DPO beta={beta}'}] step {step:4d} | loss {loss.item():.3f} | "
                      f"récompense {reward:.3f} | KL {kl:.2f} | {time.time() - t0:.0f}s")
    return policy, history


# ---------------------------------------------------------------------------
# 4. PPO (baseline « PPO-GT » : vraie récompense = classifieur)
# ---------------------------------------------------------------------------
def _ppo_forward(model, value_head, seqs, attn, pos, P):
    out = model(input_ids=seqs, attention_mask=attn, position_ids=pos, output_hidden_states=True)
    lp = torch.gather(F.log_softmax(out.logits[:, P - 1:-1], -1), 2, seqs[:, P:].unsqueeze(-1)).squeeze(-1)
    values = value_head(out.hidden_states[-1][:, P - 1:-1]).squeeze(-1) if value_head is not None else None
    return lp, values


def _gae(rewards, values, mask, gamma=1.0, lam=0.95):
    T = rewards.shape[1]
    adv = torch.zeros_like(rewards)
    last = torch.zeros(rewards.shape[0], device=rewards.device)
    for t in reversed(range(T)):
        next_v = values[:, t + 1] * mask[:, t + 1] if t + 1 < T else torch.zeros_like(last)
        next_m = mask[:, t + 1] if t + 1 < T else torch.zeros_like(last)
        delta = rewards[:, t] + gamma * next_v - values[:, t]
        last = delta + gamma * lam * next_m * last
        adv[:, t] = last
    return adv * mask, adv + values


def train_ppo(S, train_prompts, kl_coef=0.05, n_iters=100, batch=32, mini_batch=8, ppo_epochs=4,
              lr=1.41e-5, clip=0.2, vf_coef=0.1, eval_every=10, seed=0, reward_fn=None, name=None):
    """Entraîne une politique avec PPO. reward_fn(texts) -> notes ; par défaut le classifieur."""
    rng = random.Random(seed)
    reward_fn = reward_fn or S.score
    tok, dev = S.tokenizer, S.device
    policy = copy.deepcopy(S.ref_model)
    for p in policy.parameters():
        p.requires_grad = True
    policy.eval()
    value_head = nn.Linear(policy.config.n_embd, 1).to(dev)
    params = list(policy.parameters()) + list(value_head.parameters())
    opt = torch.optim.Adam(params, lr=lr)

    history = [{"step": 0, "reward": S.ref_reward, "kl": S.ref_kl}]
    t0 = time.time()
    for it in range(1, n_iters + 1):
        prompts = rng.sample(train_prompts, batch)
        enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            seqs = policy.generate(**enc, do_sample=True, top_k=0, top_p=1.0,
                                   max_new_tokens=S.max_new_tokens, pad_token_id=tok.eos_token_id)
        P = enc["input_ids"].shape[1]
        gen = seqs[:, P:]
        mask = (gen != tok.eos_token_id).float()
        mask[:, 0] = 1.0
        attn = torch.cat([enc["attention_mask"], mask.long()], dim=1)
        pos = (attn.cumsum(-1) - 1).clamp(min=0)

        texts = tok.batch_decode(gen, skip_special_tokens=True)
        scores = torch.tensor(reward_fn([p + t for p, t in zip(prompts, texts)]), device=dev, dtype=torch.float)

        with torch.no_grad():
            old_lp, old_values = _ppo_forward(policy, value_head, seqs, attn, pos, P)
            ref_lp, _ = _ppo_forward(S.ref_model, None, seqs, attn, pos, P)
            rewards = -kl_coef * (old_lp - ref_lp) * mask
            last = (mask.sum(-1) - 1).long()
            rewards[torch.arange(batch), last] += scores
            adv, returns = _gae(rewards, old_values * mask, mask)
            valid = adv[mask.bool()]
            adv = (adv - valid.mean()) / (valid.std() + 1e-8) * mask

        for _ in range(ppo_epochs):
            order = torch.randperm(batch)
            for b in range(0, batch, mini_batch):
                idx = order[b:b + mini_batch]
                new_lp, new_values = _ppo_forward(policy, value_head, seqs[idx], attn[idx], pos[idx], P)
                m = mask[idx]
                ratio = torch.exp(new_lp - old_lp[idx])
                pg = torch.max(-adv[idx] * ratio, -adv[idx] * ratio.clamp(1 - clip, 1 + clip))
                loss = ((pg * m).sum() / m.sum()
                        + vf_coef * 0.5 * (((new_values - returns[idx]) ** 2) * m).sum() / m.sum())
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()

        if it % eval_every == 0:
            reward, kl, _ = evaluate(S, policy)
            history.append({"step": it, "reward": reward, "kl": kl})
            print(f"[{name or f'PPO kl_coef={kl_coef}'}] itération {it:3d} | "
                  f"récompense {reward:.3f} | KL {kl:.2f} | {time.time() - t0:.0f}s")
    return policy, history


# ---------------------------------------------------------------------------
# 5. Variation : préférences bruitées
# ---------------------------------------------------------------------------
def add_noise(pairs, rate, seed=0):
    """Inverse chosen et rejected sur une proportion `rate` des paires (humain qui se trompe)."""
    rng = random.Random(seed)
    noisy = []
    for p in pairs:
        p = dict(p)
        if rng.random() < rate:
            p["chosen"], p["rejected"] = p["rejected"], p["chosen"]
            p["r_chosen"], p["r_rejected"] = p.get("r_rejected"), p.get("r_chosen")
        noisy.append(p)
    return noisy


# ---------------------------------------------------------------------------
# 6. Modèle de récompense (étape 1 du RLHF classique)
# ---------------------------------------------------------------------------
class RewardModel(nn.Module):
    """GPT-2 (initialisé depuis π_ref) + une tête linéaire qui donne une note."""

    def __init__(self, base_model):
        super().__init__()
        self.body = copy.deepcopy(base_model)
        for p in self.body.parameters():
            p.requires_grad = True
        self.head = nn.Linear(self.body.config.n_embd, 1)

    def forward(self, ids, attn):
        # on passe seulement par le transformer (pas la tête de langage) → beaucoup plus rapide
        h = self.body.transformer(input_ids=ids, attention_mask=attn).last_hidden_state
        last = attn.sum(-1) - 1                            # dernier vrai token
        return self.head(h[torch.arange(ids.shape[0]), last]).squeeze(-1)


def _encode_right(S, texts, max_len=64):
    tok = S.tokenizer
    all_ids = [tok(t)["input_ids"][:max_len] or [tok.eos_token_id] for t in texts]
    L = max(len(x) for x in all_ids)
    ids = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x in all_ids], device=S.device)
    attn = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in all_ids], device=S.device)
    return ids, attn


def train_reward_model(S, train_pairs, lr=1e-5, batch_size=16, n_epochs=1, seed=0, clean_pairs=None):
    """Entraîne un modèle de récompense sur les paires (loss de Bradley-Terry).

    Renvoie (reward_fn, précision), où reward_fn(texts) -> notes normalisées, et
    précision = % de paires de `clean_pairs` (vrais labels) que le modèle classe correctement.
    """
    rng = random.Random(seed)
    rm = RewardModel(S.ref_model).to(S.device)
    rm.eval()                                              # pas de dropout
    opt = torch.optim.Adam(rm.parameters(), lr=lr)
    t0 = time.time()
    for _ in range(n_epochs):
        order = list(range(len(train_pairs)))
        rng.shuffle(order)
        for b in range(0, len(order), batch_size):
            batch = [train_pairs[i] for i in order[b:b + batch_size]]
            ids_c, att_c = _encode_right(S, [x["prompt"] + x["chosen"] for x in batch])
            ids_r, att_r = _encode_right(S, [x["prompt"] + x["rejected"] for x in batch])
            loss = -F.logsigmoid(rm(ids_c, att_c) - rm(ids_r, att_r)).mean()   # Bradley-Terry
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
            opt.step()
    rm.requires_grad_(False)

    @torch.no_grad()
    def raw_scores(texts, bs=32):
        out = []
        for i in range(0, len(texts), bs):
            ids, att = _encode_right(S, texts[i:i + bs])
            out += rm(ids, att).tolist()
        return out

    # normalisation des notes (moyenne 0, écart-type 1) pour PPO
    ref_texts = [x["prompt"] + x["chosen"] for x in train_pairs[:500]] + \
                [x["prompt"] + x["rejected"] for x in train_pairs[:500]]
    ref_s = np.array(raw_scores(ref_texts))
    mu, sd = float(ref_s.mean()), float(ref_s.std() + 1e-8)

    def reward_fn(texts):
        return [(s - mu) / sd for s in raw_scores(texts)]

    acc = None
    if clean_pairs is not None:
        sc = raw_scores([x["prompt"] + x["chosen"] for x in clean_pairs])
        sr = raw_scores([x["prompt"] + x["rejected"] for x in clean_pairs])
        acc = float(np.mean([a > b for a, b in zip(sc, sr)]))
    print(f"modèle de récompense entraîné en {time.time() - t0:.0f}s | précision sur les vrais labels : {acc}")
    return reward_fn, acc
