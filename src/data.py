"""Grammatical-number datasets: templated sentences + BLiMP agreement subsets."""
import json, random, urllib.request
import pandas as pd

SEED = 0

# ---------------------------------------------------------------------------
# 1. Templated agreement data (main set for probes + LEACE)
# ---------------------------------------------------------------------------
# Subject nouns (singular, plural). Mix of regular/irregular, animate/inanimate.
SUBJECTS = [
    ("dog", "dogs"), ("cat", "cats"), ("teacher", "teachers"), ("doctor", "doctors"),
    ("student", "students"), ("author", "authors"), ("farmer", "farmers"),
    ("pilot", "pilots"), ("singer", "singers"), ("lawyer", "lawyers"),
    ("officer", "officers"), ("nurse", "nurses"), ("manager", "managers"),
    ("player", "players"), ("friend", "friends"), ("horse", "horses"),
    ("child", "children"), ("man", "men"), ("woman", "women"), ("mouse", "mice"),
    ("wolf", "wolves"), ("goose", "geese"), ("baby", "babies"), ("company", "companies"),
    ("city", "cities"), ("story", "stories"), ("key", "keys"), ("book", "books"),
    ("car", "cars"), ("house", "houses"), ("bridge", "bridges"), ("letter", "letters"),
    ("picture", "pictures"), ("bus", "buses"), ("glass", "glasses"), ("knife", "knives"),
    ("leaf", "leaves"), ("report", "reports"), ("painting", "paintings"),
    ("bottle", "bottles"), ("chair", "chairs"), ("computer", "computers"),
]
# Attractor nouns (no overlap with subjects).
ATTRACTORS = [
    ("table", "tables"), ("cabinet", "cabinets"), ("river", "rivers"), ("door", "doors"),
    ("garden", "gardens"), ("building", "buildings"), ("window", "windows"),
    ("machine", "machines"), ("tree", "trees"), ("road", "roads"), ("wall", "walls"),
    ("office", "offices"), ("bench", "benches"), ("lamp", "lamps"), ("desk", "desks"),
    ("fence", "fences"), ("mountain", "mountains"), ("shelf", "shelves"),
]
# Animate attractors for relative clauses, so "the X that the Y sees" makes sense.
RC_ATTRACTORS = [
    ("neighbor", "neighbors"), ("guard", "guards"), ("visitor", "visitors"),
    ("artist", "artists"), ("king", "kings"), ("soldier", "soldiers"), ("boy", "boys"),
    ("girl", "girls"), ("chef", "chefs"), ("judge", "judges"), ("actor", "actors"),
]
PREPS = ["near the", "behind the", "next to the", "beside the", "by the"]
# Verbs inside the relative clause, agreeing with the attractor: (singular, plural).
RC_VERBS = [("likes", "like"), ("sees", "see"), ("knows", "know"),
            ("watches", "watch"), ("helps", "help")]
# Target verb pairs: (singular, plural). Should be single tokens in GPT-2 / Pythia.
TARGET_VERBS = [("is", "are"), ("was", "were"), ("has", "have")]


def make_templated(n_per_cell=4, seed=SEED):
    """Conditions:
      simple : The {S}
      pp     : The {S} {prep} {A}               (attractor in a prepositional phrase)
      rc     : The {S} that the {A} {rc_verb}   (attractor inside an object relative clause)
    Label = subject number (0 = singular, 1 = plural). The attractor's number varies
    independently, so we can check that a probe reads the *subject*, not the nearest noun.
    """
    rng = random.Random(seed)
    rows = []
    for lemma_id, (s_sg, s_pl) in enumerate(SUBJECTS):
        for subj_num, subj in enumerate([s_sg, s_pl]):
            cells = [("simple", None)] + [(c, a) for c in ("pp", "rc") for a in (0, 1)]
            for cond, attr_num in cells:
                reps = 1 if cond == "simple" else n_per_cell
                for _ in range(reps):
                    vp = rng.choice(TARGET_VERBS)
                    prefix = f"The {subj}"
                    attr = None
                    if cond == "pp":
                        attr = rng.choice(ATTRACTORS)[attr_num]
                        prefix += f" {rng.choice(PREPS)} {attr}"
                    elif cond == "rc":
                        attr = rng.choice(RC_ATTRACTORS)[attr_num]
                        prefix += f" that the {attr} {rng.choice(RC_VERBS)[attr_num]}"
                    rows.append(dict(
                        source="template", condition=cond, prefix=prefix,
                        subject=subj, subject_lemma=s_sg, subject_number=subj_num,
                        subj_char_start=4, subj_char_end=4 + len(subj),
                        attractor=attr, attractor_number=attr_num,
                        congruent=None if attr_num is None else bool(attr_num == subj_num),
                        good_word=vp[subj_num], bad_word=vp[1 - subj_num],
                    ))
    df = pd.DataFrame(rows).drop_duplicates(subset=["prefix", "good_word"]).reset_index(drop=True)
    return df


def split_by_lemma(df, frac=(0.7, 0.15, 0.15), seed=SEED):
    """Hold out whole subject nouns, so test sentences use nouns the probe never saw."""
    lemmas = sorted(df.subject_lemma.unique())
    random.Random(seed).shuffle(lemmas)
    n_tr = round(frac[0] * len(lemmas)); n_va = round(frac[1] * len(lemmas))
    split_of = {l: "train" for l in lemmas[:n_tr]}
    split_of.update({l: "val" for l in lemmas[n_tr:n_tr + n_va]})
    split_of.update({l: "test" for l in lemmas[n_tr + n_va:]})
    df = df.copy()
    df["split"] = df.subject_lemma.map(split_of)
    return df


def add_control_labels(df, seed=SEED):
    """Hewitt & Liang control task: one random label per subject word *type*."""
    rng = random.Random(seed + 1)
    words = sorted(df.subject.dropna().unique())
    ctrl = {w: rng.randint(0, 1) for w in words}
    df = df.copy()
    df["control_label"] = df.subject.map(ctrl)
    return df


# ---------------------------------------------------------------------------
# 2. BLiMP agreement subsets (curated, used as an out-of-distribution eval set)
# ---------------------------------------------------------------------------
BLIMP_URL = "https://raw.githubusercontent.com/alexwarstadt/blimp/master/data/{}.jsonl"
BLIMP_SUBSETS = {  # all use BLiMP's "one_prefix" format: shared prefix, differing verb
    "regular_plural_subject_verb_agreement_1": "blimp_regular",
    "irregular_plural_subject_verb_agreement_1": "blimp_irregular",
    "distractor_agreement_relational_noun": "blimp_pp",
    "distractor_agreement_relative_clause": "blimp_rc",
}
SG_FORMS = {"is", "was", "has", "does", "isn't", "wasn't", "hasn't", "doesn't"}
PL_FORMS = {"are", "were", "have", "do", "aren't", "weren't", "haven't", "don't"}


def _blimp_label(good, bad):
    """Infer subject number from the correct verb form; None if unclear."""
    if good in SG_FORMS and bad in PL_FORMS: return 0
    if good in PL_FORMS and bad in SG_FORMS: return 1
    g, b = good.split()[0], bad.split()[0]          # handle "looks like" / "look like"
    if g in (b + "s", b + "es"): return 0           # good verb has the -s suffix
    if b in (g + "s", g + "es"): return 1
    return None


def load_blimp():
    rows, dropped = [], 0
    for uid, cond in BLIMP_SUBSETS.items():
        with urllib.request.urlopen(BLIMP_URL.format(uid)) as f:
            for line in f.read().decode().splitlines():
                ex = json.loads(line)
                g, b = ex["one_prefix_word_good"], ex["one_prefix_word_bad"]
                lab = _blimp_label(g, b)
                if lab is None:
                    dropped += 1; continue
                rows.append(dict(
                    source="blimp", condition=cond, prefix=ex["one_prefix_prefix"],
                    subject=None, subject_lemma=None, subject_number=lab,
                    subj_char_start=None, subj_char_end=None,
                    attractor=None, attractor_number=None, congruent=None,
                    good_word=g, bad_word=b, split="blimp_eval", control_label=None,
                    blimp_uid=uid, blimp_pair_id=ex["pairID"],
                ))
    print(f"BLiMP: kept {len(rows)}, dropped {dropped} with unclear number")
    return pd.DataFrame(rows)


def build_all(seed=SEED):
    """Templates + BLiMP in one table with a stable item_id."""
    template = add_control_labels(split_by_lemma(make_templated(seed=seed), seed=seed), seed=seed)
    data = pd.concat([template, load_blimp()], ignore_index=True)
    data.insert(0, "item_id", range(len(data)))
    return data


def load_data(data_dir="data"):
    """Read the committed JSONL files (templates + BLiMP) in item_id order.
    JSONL round-trips nullable columns as float, so restore their dtypes."""
    data = pd.concat([pd.read_json(f"{data_dir}/agreement_{s}.jsonl", lines=True)
                      for s in ("template", "blimp")], ignore_index=True)
    data = data.sort_values("item_id").reset_index(drop=True)
    data["congruent"] = data.congruent.astype("boolean")
    for c in ("attractor_number", "control_label", "subj_char_start", "subj_char_end"):
        data[c] = data[c].astype("Int64")
    return data
