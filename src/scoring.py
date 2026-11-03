"""Shared scoring conventions. Both teammates import from here."""
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from .data import TARGET_VERBS

device = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available()
          else "cpu")


def load_model(name):
    tok = AutoTokenizer.from_pretrained(name)
    # float32 explicitly: transformers >= 5 loads in the checkpoint dtype, and Pythia ships float16.
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(device).eval()
    # Every target verb must be one token, so the logit difference is at one position.
    for sg, pl in TARGET_VERBS:
        for w in (sg, pl):
            ids = tok.encode(" " + w, add_special_tokens=False)
            assert len(ids) == 1, f"{name}: ' {w}' is {len(ids)} tokens"
    return tok, model


def encode_prefix(tok, prefix):
    """Shared convention (Person B uses the same): BOS + prefix, no special tokens."""
    return [tok.bos_token_id] + tok.encode(prefix, add_special_tokens=False)


@torch.no_grad()
def continuation_logprob(model, tok, prefixes, words, batch_size=64):
    """log p(word | BOS + prefix), summed over the word's tokens.
    For single-token words, lp(good) - lp(bad) equals logit(good) - logit(bad)."""
    out = []
    for i in range(0, len(prefixes), batch_size):
        seqs, spans = [], []
        for p, w in zip(prefixes[i:i + batch_size], words[i:i + batch_size]):
            p_ids = encode_prefix(tok, p)
            w_ids = tok.encode(" " + w, add_special_tokens=False)
            seqs.append(p_ids + w_ids)
            spans.append((len(p_ids), len(p_ids) + len(w_ids)))
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), tok.eos_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, s in enumerate(seqs):          # right padding: positions stay correct
            ids[j, :len(s)] = torch.tensor(s); mask[j, :len(s)] = 1
        logp = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.float().log_softmax(-1)
        for j, (s, e) in enumerate(spans):
            tgt = ids[j, s:e].to(device)
            out.append(logp[j, s - 1:e - 1].gather(-1, tgt[:, None]).sum().item())
    return np.array(out)


def behavior_check(name, data):
    tok, model = load_model(name)
    prefixes = data.prefix.tolist()
    good = continuation_logprob(model, tok, prefixes, data.good_word.tolist())
    bad = continuation_logprob(model, tok, prefixes, data.bad_word.tolist())
    res = data[["item_id", "source", "condition", "congruent", "subject_number"]].copy()
    res["model"] = name
    res["logit_diff"] = good - bad
    res["correct"] = res.logit_diff > 0
    del model; torch.cuda.empty_cache()
    return res


def token_positions(tok, prefix, subj_start=None, subj_end=None):
    """Indices into encode_prefix(tok, prefix) (BOS is index 0).
    Returns (subject's last token, final prefix token)."""
    offs = tok(prefix, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    subj = None
    if subj_start is not None and not pd.isna(subj_start):  # skip None/NaN/NA
        subj = 1 + max(i for i, (a, b) in enumerate(offs) if a < subj_end and b > subj_start)
    return subj, len(offs)
