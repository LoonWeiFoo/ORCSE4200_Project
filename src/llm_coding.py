"""OpenAI coding of ASAM narratives (guide Phase 1.2).

Settings are placeholders: the notebook sets them before calling anything, e.g.
    import llm_coding as lc
    lc.CACHE = ROOT / "data/processed/llm_codes.parquet"
    lc.TAB = TAB
    lc.MODEL = CFG["llm"]["model"]
    lc.EXAMPLES = [...]
The OpenAI client is created on first use, so load the .env file before the first call.
"""
import json
import time

import pandas as pd
from sklearn.metrics import cohen_kappa_score

# ---- settings, filled in from the notebook ----
ID = "reference"      # record ID column
CACHE = None          # Path to llm_codes.parquet
TAB = None            # Path to outputs/tables
MODEL = None          # model name, from config.yaml
EXAMPLES = []         # 5-6 (narrative, codes) pairs hand-coded by the team

# ---- fields and prompt ----
FIELDS = {
    "attack_type": ["theft or robbery", "armed robbery", "failed boarding",
                    "hijacking", "kidnapping", "other"],
    "boarded": ["yes", "no", "unclear"],
    "vessel_status": ["anchored", "berthed", "underway", "unknown"],
    "violence": ["none", "threatened", "injury", "death", "unknown"],
    "state_actor": ["yes", "no"],
}
SYSTEM_PROMPT = (
    "You code maritime piracy incident reports. Return a JSON object with exactly "
    "these keys, each set to one of the allowed values:\n"
    + "\n".join(f"{k}: {' | '.join(v)}" for k, v in FIELDS.items())
    + "\nstate_actor is yes only for attacks by states or state-backed groups "
      "(missiles, drones, navies). Narratives are cut at 254 characters; "
      "if the text does not say, use unclear, unknown or other."
)

_client = None


def client():
    """Create the OpenAI client on first use (reads OPENAI_API_KEY from the environment)."""
    global _client
    if _client is None:
        from openai import OpenAI
        _client = OpenAI()
    return _client


def build_messages(row):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for text, codes in EXAMPLES:
        msgs += [{"role": "user", "content": text},
                 {"role": "assistant", "content": json.dumps(codes)}]
    msgs.append({"role": "user", "content":
                 f"Date: {row.dateofocc}\nRegion: {row.region}\nNarrative: {row.descriptio}"})
    return msgs


def clean(codes):
    """Keep only allowed values; anything else becomes missing."""
    return {k: codes.get(k) if codes.get(k) in v else None for k, v in FIELDS.items()}


def code_one(row, retries=3):
    for i in range(retries):
        try:
            resp = client().chat.completions.create(
                model=MODEL, temperature=0,
                response_format={"type": "json_object"},
                messages=build_messages(row))
            return clean(json.loads(resp.choices[0].message.content))
        except Exception as e:
            print(getattr(row, ID), e)
            time.sleep(2 ** i)
    return {k: None for k in FIELDS}


def run(records, save_every=50):
    """Code every record not already in the cache; save as it goes. Returns the full cache."""
    if CACHE is None or MODEL is None:
        raise ValueError("Set lc.CACHE and lc.MODEL in the notebook first.")
    cache = (pd.read_parquet(CACHE) if CACHE.exists()
             else pd.DataFrame(columns=[ID, *FIELDS, "model", "run_date"]))
    todo = records[~records[ID].isin(cache[ID])]
    batch = []
    for n, row in enumerate(todo.itertuples(index=False), 1):
        batch.append({ID: getattr(row, ID), **code_one(row), "model": MODEL,
                      "run_date": pd.Timestamp.today().date().isoformat()})
        if n % save_every == 0 or n == len(todo):
            cache = pd.concat([cache, pd.DataFrame(batch)], ignore_index=True)
            cache.to_parquet(CACHE)
            batch = []
            print(f"{n}/{len(todo)} coded")
    return cache


def kappa_table(codes):
    """Agreement between the two coders and the model, field by field (table A0)."""
    a = pd.read_csv(TAB / "A0_handcode_coder_A_filled.csv").set_index(ID)
    b = pd.read_csv(TAB / "A0_handcode_coder_B_filled.csv").set_index(ID)
    m = codes.set_index(ID).loc[a.index]
    rows = []
    for f in FIELDS:
        A_, B_, M_ = (x[f].fillna("missing").astype(str) for x in (a, b.loc[a.index], m))
        rows.append({"field": f,
                     "kappa_A_B": cohen_kappa_score(A_, B_),
                     "kappa_A_model": cohen_kappa_score(A_, M_),
                     "kappa_B_model": cohen_kappa_score(B_, M_)})
    out = pd.DataFrame(rows).round(2)
    out["use"] = out[["kappa_A_model", "kappa_B_model"]].min(axis=1) >= 0.6
    out.to_csv(TAB / "A0_llm_validation.csv", index=False)
    return out


SEVERITY = {"theft or robbery": 1, "armed robbery": 2,
            "hijacking": 5, "kidnapping": 5}   # assumption: state it and vary it in E4


def derived(codes, attacks_with_zone, last_train_year=2021):
    """Severity weight per attack and anchored share per zone (training years only)."""
    d = attacks_with_zone.merge(codes, on=ID, how="left")
    d["severity"] = d["attack_type"].map(SEVERITY).fillna(1)   # failed boarding, other, missing = 1
    train = d[pd.to_datetime(d["dateofocc"]).dt.year <= last_train_year]
    anchored_share = (train.groupby(["region", "zone"])["vessel_status"]
                      .apply(lambda s: s.isin(["anchored", "berthed"]).mean())
                      .rename("anchored_share"))
    return d, anchored_share
