
import os
import json
import warnings
import re
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.linear_model import Ridge
from sklearn.linear_model import LogisticRegression
from itertools import combinations
from dataclasses import dataclass
from xgboost import XGBClassifier


try:
    from lime.lime_tabular import LimeTabularExplainer
    Has_Lime = True
except Exception:
    Has_Lime = False

warnings.filterwarnings("ignore")

@dataclass
class DatasetSpec:
    name: str
    target: str
    num_cols: list
    cat_cols: list
    features: list
    prompt_enums: dict | None = None
    reader: Optional[dict] = None   
    target_mapping: Optional[dict] = None 
    display_name: Optional[str] = None

# Adult 
ADULT_SPEC = DatasetSpec(
    name="adult",
    target="income",
    num_cols=['age','fnlwgt','education-num','capital-gain','capital-loss','hours-per-week'],
    cat_cols=['workclass','education','marital-status','occupation','relationship','race','sex','native-country'],
    features=['age','fnlwgt','education-num','capital-gain','capital-loss','hours-per-week',
              'workclass','education','marital-status','occupation','relationship','race','sex','native-country'],
    prompt_enums={
        "edu_num": {"Preschool":1,"1st-4th":2,"5th-6th":3,"7th-8th":4,"9th":5,"10th":6,"11th":7,"12th":8,
                    "HS-grad":9,"Some-college":10,"Assoc-voc":11,"Assoc-acdm":12,"Bachelors":13,"Masters":14,"Prof-school":15,"Doctorate":16},
        "cap_gain_choices": [0, 7688, 14084, 99999],
        "cap_loss_choices": [0, 1887, 1977, 2415],
    },
    reader={
        'header': None,
        'names': [
            'age','workclass','fnlwgt','education','education-num','marital-status',
            'occupation','relationship','race','sex','capital-gain','capital-loss',
            'hours-per-week','native-country','income'
        ],
        'sep': ', ', 'na_values': '?', 'engine': 'python'
    },
    target_mapping={'income': {'>50K':1, '<=50K':0}}
)
# Kaggle Pima Indians Diabetes
DIABETES_SPEC = DatasetSpec(
    name="diabetes",                  
    target="Outcome",                 
    num_cols=[
        "Pregnancies","Glucose","BloodPressure","SkinThickness",
        "Insulin","BMI","DiabetesPedigreeFunction","Age"
    ],
    cat_cols=[],                      
    features=[
        "Pregnancies","Glucose","BloodPressure","SkinThickness",
        "Insulin","BMI","DiabetesPedigreeFunction","Age"
    ],
    prompt_enums=None,
    reader={"header": 0, "sep": ","},
    target_mapping=None,
)

# Bank Marketing
MARKETING_SPEC = DatasetSpec(
    name="marketing",                 
    target="y",                       
    num_cols=[
        "age", "balance", "day", "duration", "campaign", "pdays", "previous"
    ],
    cat_cols=[
        "job", "marital", "education", "default", "housing", "loan",
        "contact", "month", "poutcome"
    ],
    features=[
        "age", "job", "marital", "education", "default", "balance", "housing",
        "loan", "contact", "day", "month", "duration", "campaign",
        "pdays", "previous", "poutcome"
    ],
    prompt_enums=None,
    reader={"header": 0, "sep": ";", "quotechar": '"', "na_values": "unknown", "engine": "python"},
    target_mapping={"y": {"yes": 1, "no": 0}},
)
# CANCER
CANCER_COLS = [
    "class", "age", "menopause", "tumor-size", "inv-nodes",
    "node-caps", "deg-malig", "breast", "breast-quad", "irradiat"
]

CANCER_SPEC = DatasetSpec(
    name="cancer",                 
    target="class",               
    num_cols=[
        "deg-malig"
    ],
    cat_cols=[
        "age", "menopause", "tumor-size", "inv-nodes",
        "node-caps", "breast", "breast-quad", "irradiat"
    ],
    features=[
        "age", "menopause", "tumor-size", "inv-nodes",
        "node-caps", "deg-malig", "breast", "breast-quad", "irradiat"
    ],
    prompt_enums=None,
    reader={"header": None, "names": CANCER_COLS, "sep": ",", "na_values": "?", "engine": "python"},
    target_mapping={"class": {"no-recurrence-events": 0, "recurrence-events": 1}},
)

# Telco Customer Churn 
CHURN_SPEC = DatasetSpec(
    name="churn",                     
    target="Churn",                 
    num_cols=[
        "SeniorCitizen",              
        "tenure",
        "MonthlyCharges",
        "TotalCharges",               
    ],
    cat_cols=[
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
    ],
    features=[
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "MonthlyCharges",
        "TotalCharges",
    ],
    prompt_enums=None,  
    reader={
        "header": 0,
        "sep": ",",
        "na_values": ["", " "],
        "engine": "python",
    },
    target_mapping={"Churn": {"Yes": 1, "No": 0}},
)

BLOOD_SPEC = DatasetSpec(
    name="blood",                  
    target="Class",               
    num_cols=["Recency", "Frequency", "Monetary", "Time"],
    cat_cols=[],
    features=["Recency", "Frequency", "Monetary", "Time"],
    prompt_enums=None,
    reader={"header": 0, "sep": ",", "engine": "python"},
    target_mapping=None,
)

HEART_SPEC = DatasetSpec(
    name="heart",                  
    target="Heart Attack",         
    num_cols=[
        "Age",
        "Height(cm)",
        "Weight(kg)",
        "Blood Pressure(mmHg)",
        "Cholesterol(mg/dL)",
        "Glucose(mg/dL)",
        "Exercise(hours/week)"
    ],
    cat_cols=[
        "Gender",   
        "Smoker"    
    ],
    features=[
        "Age",
        "Gender",
        "Height(cm)",
        "Weight(kg)",
        "Blood Pressure(mmHg)",
        "Cholesterol(mg/dL)",
        "Glucose(mg/dL)",
        "Smoker",
        "Exercise(hours/week)"
    ],
    prompt_enums={
        "Gender": ["Male", "Female"],
        "Smoker": ["Yes", "No"]
    },
    reader={"header": 0, "sep": ",", "engine": "python"},
    target_mapping=None,
)



DATASET_REGISTRY = {
    "adult": ADULT_SPEC,
    "diabetes": DIABETES_SPEC,
    "marketing": MARKETING_SPEC,
    "cancer": CANCER_SPEC,
    "churn": CHURN_SPEC,
    "blood": BLOOD_SPEC,
    "heart": HEART_SPEC
}


ACTIVE_SPEC = ADULT_SPEC  

def set_active_spec(spec: DatasetSpec):
    global ACTIVE_SPEC, num_cols, cat_cols, features, target
    ACTIVE_SPEC = spec
    num_cols = spec.num_cols
    cat_cols = spec.cat_cols
    features = spec.features
    target = spec.target


set_active_spec(ADULT_SPEC)

@dataclass
class Splits:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame



def load_dataset(dataset: str, path: str) -> Tuple[pd.DataFrame, DatasetSpec]:
    ds = DATASET_REGISTRY.get(dataset.lower())
    if ds is None:
        raise ValueError(f"Unknown dataset '{dataset}'. Available: {list(DATASET_REGISTRY)}")
    set_active_spec(ds)

    reader_kwargs = ds.reader or {}
    df = pd.read_csv(path, **reader_kwargs) if reader_kwargs else pd.read_csv(path)

    if ds.target_mapping and ds.target in df.columns:
        mp = ds.target_mapping.get(ds.target, None)
        if mp:
            df[ds.target] = df[ds.target].astype(str).str.strip().map(mp)

    need = ds.features + [ds.target]
    if not set(need).issubset(df.columns):
        missing = [c for c in need if c not in df.columns]
        raise ValueError(f"Missing columns in {dataset}: {missing}")
    df = df.dropna(subset=need).reset_index(drop=True)
    return df, ds

def split_data(df: pd.DataFrame, seed: int = 42) -> Splits:
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=seed, stratify=df[target])
    train_df, val_df  = train_test_split(train_df, test_size=0.2, random_state=seed, stratify=train_df[target])
    return Splits(train_df=train_df, val_df=val_df, test_df=test_df)


def make_preprocess_pipeline(num_cols: list, cat_cols: list) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        ],
        remainder='drop'
    )

def train_logreg(X_train: pd.DataFrame, y_train: pd.Series,
                          random_state: int = 0) -> Pipeline:
    preprocess = make_preprocess_pipeline(num_cols, cat_cols)  
    clf = LogisticRegression(
        solver="lbfgs", max_iter=1000, random_state=random_state
    )
    model = Pipeline([("prep", preprocess), ("clf", clf)])
    model.fit(X_train, y_train)
    return model

def train_xgb_blackbox(X_train: pd.DataFrame, y_train: pd.Series,
                       random_state: int = 0) -> Pipeline:
    preprocess = make_preprocess_pipeline(num_cols, cat_cols)
    xgb = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.1, subsample=1, colsample_bytree=1,
        reg_lambda=1.0, n_jobs=-1, random_state=random_state, eval_metric='logloss'
    )
    black_box = Pipeline([("prep", preprocess), ("clf", xgb)])
    black_box.fit(X_train, y_train)
    return black_box


def evaluate_blackbox(black_box: Pipeline, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
    proba = black_box.predict_proba(X)[:,1]
    return {
        "auc": float(roc_auc_score(y, proba)),
        "acc": float(accuracy_score(y, (proba > 0.5).astype(int)))
    }

def categorical_preferences(df: pd.DataFrame, cat_cols: list, top_k: int = 3) -> Dict[str, List[Tuple[str, float]]]:
    prefs = {}
    for c in cat_cols:
        vc = (df[c].astype(str).str.strip()).value_counts(normalize=True, dropna=True)
        items = [(k, float(v)) for k, v in vc.head(top_k).items()]
        prefs[c] = items
    return prefs


def build_prompt_with_user_context(
    x0: pd.Series,
    df: pd.DataFrame,
    context: str,
    n_samples: int = 12,
    example_rows: int = 8,
    topk_cat: int = 5,
) -> str:

    import numpy as np, pandas as pd, json, math

    spec = ACTIVE_SPEC
    dataset_label = getattr(spec, "display_name", spec.name)

    def _json_default(o):
        if isinstance(o, (np.integer,)):  return int(o)
        if isinstance(o, (np.floating,)):
            v = float(o);  return v if math.isfinite(v) else None
        if isinstance(o, (np.bool_,)):    return bool(o)
        try:
            if pd.isna(o): return None
        except Exception:
            pass
        return o

    def _get_target_value(x_row: pd.Series) -> object:
        if spec.target in x_row.index:
            return x_row[spec.target]
        try:
            return df.loc[x_row.name, spec.target]
        except Exception:
            return df[spec.target].mode().iloc[0]

    tval_x0 = _get_target_value(x0)
    cols_needed = list(dict.fromkeys(spec.features + [spec.target]))
    orig_x = {k: (x0[k] if k in x0.index else tval_x0) for k in cols_needed}
    orig_x_json = json.dumps(orig_x, ensure_ascii=False, default=_json_default)


    if len(df) > 0 and example_rows > 0:
        df_clean = df[cols_needed].dropna()
        tval_x0 = orig_x[spec.target] 
        same_cls = df_clean[df_clean[spec.target] == tval_x0]
        need = min(example_rows, len(df_clean))
        if len(same_cls) >= need:
            ex_df = same_cls.sample(n=need, random_state=0)
        else:
            take_same = min(len(same_cls), need)
            rest_need = need - take_same
            part_same = same_cls.sample(n=take_same, random_state=0) if take_same > 0 else same_cls.head(0)
            pool_rest = df_clean.drop(part_same.index)
            part_fill = pool_rest.sample(n=rest_need, random_state=1) if rest_need > 0 and len(pool_rest) > 0 else pool_rest.head(0)
            ex_df = pd.concat([part_same, part_fill], axis=0)
    else:
        ex_df = pd.DataFrame(columns=cols_needed)
    example_data = json.dumps(ex_df.to_dict(orient="records"), ensure_ascii=False, default=_json_default)

    def _dtype_of(v):
        import numpy as _np
        return "number" if isinstance(v, (int, float, _np.integer, _np.floating)) else "string"
    feature_lines = [f'- "{c}": {_dtype_of(x0[c])} // feature' for c in spec.features]
    feature_text = "\n".join(feature_lines)

    cat_hint_text = ""
    if spec.cat_cols:
        lines = []
        for c in spec.cat_cols:
            vc = df[c].astype(str).str.strip().value_counts(normalize=True)
            topv = [f'{k} (~{p:.0%})' for k, p in vc.head(topk_cat).items()]
            vals = ", ".join(topv) or "N/A"
            lines.append(f'- {c}: {vals}')
        cat_hint_text = "\nCategorical frequency hints (prefer when changing categories):\n" + "\n".join(lines) + "\n"

    prompt = f"""
System role: 'You are a tabular synthetic data generation model.'

You are a synthetic data generator.
Your goal is to generate local neighborhood samples for the LIME interpreter, \
while ensuring that the generated data matches the given examples \
in terms of causal structure, feature and label distribution.

I will give you real examples first.
Dataset: {spec.name}    Target column: {spec.target}

Example Data (JSON list of rows):
{example_data}

Features (auto-detected; keys and types):
{feature_text}

Context:
{context.strip()}

Output Format:
Return exactly one JSON object:
{{
  "samples": [
    {{"<feature_1>": <value>, ..., "{spec.target}": <same as x['{spec.target}']>}},
    ...
  ]
}}

Constraints:
- Generate {n_samples} rows.
- For EACH row, edit 2-3 distinct features relative to the given x.
- Keep "{spec.target}" identical to x.
- No row may be identical to x; no duplicate rows across the set.
- Match x's keys and value types exactly.
- DO NOT COPY THE EXAMPLES but generate realistic but new and diverse samples

Now, here is x (JSON). Generate the local neighborhood samples accordingly:
{orig_x_json}
""".strip()

    return prompt


def call_llm_generate_samples(client, model: str, prompt: str,
                              temperature: float = 0.4, top_p: float = 0.9, max_tokens: int = 12000) -> str:
    completion = client.chat.completions.create(
        model=model,
        messages=[{"role":"user","content":prompt}],
        temperature=temperature, top_p=top_p, max_tokens=max_tokens,
        response_format={"type":"json_object"}
    )
    return completion.choices[0].message.content


def schema_validate_and_to_df(raw_json_str: str, x0: pd.Series, *, spec: DatasetSpec, x0_label=None) -> pd.DataFrame:
    data = json.loads(raw_json_str)
    assert isinstance(data, dict) and "samples" in data and isinstance(data["samples"], list), \
        "LLM response not in {'samples': [...]} format"
    df_gen = pd.DataFrame(data["samples"])

    want_cols = list(spec.features)
    if spec.target in df_gen.columns:
        want_cols.append(spec.target)
    df_gen = df_gen[[c for c in want_cols if c in df_gen.columns]]

    for c in spec.num_cols:
        if c in df_gen.columns:
            v = pd.to_numeric(df_gen[c], errors='coerce').fillna(x0[c])
            df_gen[c] = v.astype(float)
    for c in spec.cat_cols:
        if c in df_gen.columns:
            df_gen[c] = df_gen[c].astype(str).str.strip()

    if spec.target not in df_gen.columns:
        if x0_label is None:
            raise ValueError(f"LLM neighbors missing target '{spec.target}'")
        df_gen[spec.target] = x0_label
    else:
        if x0_label is not None:
            df_gen[spec.target] = x0_label

    return df_gen


def enforce_min_changes_and_diversity(
    x0: pd.Series,
    neigh_df: pd.DataFrame,
    df_full: pd.DataFrame,
    spec: Optional[DatasetSpec] = None,
    min_changes: int = 2,
    target_n: Optional[int] = None,
    rng_seed: int = 0,
) -> pd.DataFrame:
    import numpy as np
    import pandas as pd

    spec = spec or ACTIVE_SPEC
    rng = np.random.default_rng(rng_seed)
    feat_cols = spec.features

    if len(neigh_df) == 0:
        return neigh_df

    if all(c in neigh_df.columns for c in feat_cols):
        mask_same = (neigh_df[feat_cols] == x0[feat_cols].to_dict()).all(axis=1)
        neigh_df = neigh_df.loc[~mask_same].copy()

    if all(c in neigh_df.columns for c in feat_cols):
        neigh_df = neigh_df.drop_duplicates(subset=feat_cols)

    num_bounds = {}
    if spec.num_cols:
        Q = df_full[spec.num_cols].quantile([0.10, 0.25, 0.75, 0.90])
        for c in spec.num_cols:
            q10, q25, q75, q90 = map(float, [Q.loc[0.10, c], Q.loc[0.25, c], Q.loc[0.75, c], Q.loc[0.90, c]])
            iqr = max(1e-9, q75 - q25)
            lo = max(q10, float(x0[c]) - iqr/3.0)
            hi = min(q90, float(x0[c]) + iqr/3.0)
            num_bounds[c] = (lo, hi)

    def _nudge_numeric(val, lo, hi):
        span = max(1e-9, hi - lo)
        noise = rng.normal(loc=0.0, scale=0.20 * span)  
        v = float(val) + noise
        return float(np.clip(v, lo, hi))

    rows = []
    for _, r in neigh_df.iterrows():
        r2 = r.copy()
        changed = [c for c in feat_cols if str(r2[c]) != str(x0[c])]
        if len(changed) < min_changes and spec.num_cols:
            need = min_changes - len(changed)
            candidates = [c for c in spec.num_cols if c not in changed] or list(spec.num_cols)
            rng.shuffle(candidates)
            for c in candidates[:need]:
                lo, hi = num_bounds.get(c, (float(x0[c]) - 1.0, float(x0[c]) + 1.0))
                r2[c] = _nudge_numeric(x0[c], lo, hi)
        rows.append(r2)

    neigh_df = pd.DataFrame(rows)

    if all(c in neigh_df.columns for c in feat_cols):
        mask_same = (neigh_df[feat_cols] == x0[feat_cols].to_dict()).all(axis=1)
        neigh_df = neigh_df.loc[~mask_same].drop_duplicates(subset=feat_cols)

    if target_n is not None and len(neigh_df) < target_n and spec.num_cols:
        need = target_n - len(neigh_df)
        synth = []
        for _ in range(need * 3): 
            s = x0.copy()
            pick = rng.choice(spec.num_cols, size=min_changes, replace=False).tolist()
            for c in pick:
                lo, hi = num_bounds.get(c, (float(x0[c]) - 1.0, float(x0[c]) + 1.0))
                s[c] = _nudge_numeric(x0[c], lo, hi)
            synth.append(s)
        synth_df = pd.DataFrame(synth)[feat_cols]
        neigh_df = pd.concat([neigh_df[feat_cols], synth_df], axis=0, ignore_index=True)
        mask_same = (neigh_df[feat_cols] == x0[feat_cols].to_dict()).all(axis=1)
        neigh_df = neigh_df.loc[~mask_same].drop_duplicates(subset=feat_cols).head(target_n)

    if spec.target in neigh_df.columns and spec.target in x0.index:
        neigh_df[spec.target] = x0[spec.target]

    return neigh_df.reset_index(drop=True)

def generate_llm_neighborhood_batched(
    client,
    model: str,
    x0: pd.Series,
    df_full: pd.DataFrame,
    total_n: int,
    batch_size: int = 12,
    temperature: float = 0.4,
    top_p: float = 0.9,
    max_tokens: int = 16000,
    seed: int = 0,
    context: str = "", 
    save_dir: str | None = None,
    example_rows: int = 8
) -> pd.DataFrame:
    import math
    spec = ACTIVE_SPEC
    if not context or not context.strip():
        raise ValueError("context is required but was empty. Please pass a non-empty context string.")

    calls = max(1, math.ceil(total_n / batch_size))
    pieces = []
    if save_dir:
        os.makedirs(os.path.join(save_dir, "llm_raw"), exist_ok=True)
        os.makedirs(os.path.join(save_dir, "llm_batches_csv"), exist_ok=True)

    for i in range(calls):
        prompt = build_prompt_with_user_context(
            x0=x0, df=df_full, context=context, n_samples=batch_size, example_rows=example_rows
        )
        # print(
        #     f"\n[PROMPT] total_n={total_n}  batch={i+1}  take={batch_size}  seed={seed}\n"
        #     f"{prompt}\n[/PROMPT]\n"
        # )
        raw = call_llm_generate_samples(
            client, model, prompt,
            temperature=temperature, top_p=top_p, max_tokens=max_tokens
        )

        if save_dir:
            with open(os.path.join(save_dir, "llm_raw", f"batch_{i+1:03d}.json"), "w", encoding="utf-8") as f:
                json.dump({"prompt": prompt, "response": raw}, f, ensure_ascii=False, indent=2)

        try:
            y0 = df_full.loc[x0.name, (spec or ACTIVE_SPEC).target]
            df_i = schema_validate_and_to_df(
                raw_json_str=raw,
                x0=x0,
                spec=(spec or ACTIVE_SPEC),  
                x0_label=y0                  
            )
        except Exception as e:
            print(f"[LLM-batch {i+1}/{calls}] parse failed: {e}")
            df_i = pd.DataFrame(columns=x0.index)
        if save_dir:
            df_i.to_csv(os.path.join(save_dir, "llm_batches_csv", f"batch_{i+1:03d}.csv"), index=False)

        pieces.append(df_i)

    if len(pieces) == 0:
        return pd.DataFrame(columns=spec.features)

    neigh = pd.concat(pieces, axis=0, ignore_index=True)

    feat_cols = spec.features
    if all(c in neigh.columns for c in feat_cols):
        same_mask = (neigh[feat_cols] == x0[feat_cols].to_dict()).all(axis=1)
        neigh = neigh.loc[~same_mask]
        neigh = neigh.drop_duplicates(subset=feat_cols)

    neigh = enforce_min_changes_and_diversity(
        x0=x0, neigh_df=neigh, df_full=df_full, spec=spec,
        min_changes=2, target_n=total_n, rng_seed=seed
    )
    neigh = neigh.reset_index(drop=True)
    if save_dir:
        neigh.to_csv(os.path.join(save_dir, f"neighborhood_llm_{total_n}.csv"), index=False)
    return neigh

# LIME baseline
def lime_baseline_explain(splits, black_box, x0, top_features=None, random_state: int = 0, n_perturbations: int = 5000):
    if not Has_Lime:
        raise RuntimeError("lime is not installed. Run `pip install lime`.")
    train_df = splits.train_df
    df_feats = train_df[features].copy()
    for c in cat_cols:
        df_feats[c] = df_feats[c].astype(str).str.strip()
    x0 = x0.copy()
    for c in cat_cols:
        x0[c] = str(x0[c]).strip()
    cats_maps = {}
    for c in cat_cols:
        cats = pd.Categorical(
            pd.concat([df_feats[c], pd.Series([x0[c]])], ignore_index=True)
        )
        cats_maps[c] = list(cats.categories)
        df_feats[c] = pd.Categorical(df_feats[c], categories=cats_maps[c]).codes
    for c in num_cols:
        df_feats[c] = df_feats[c].astype(float)
    train_np = df_feats.values.astype(float)
    def decode_lime_input(arr_1d):
        out = {}
        for i, f in enumerate(features):
            if f in cat_cols:
                idx = int(round(arr_1d[i]))
                idx = max(0, min(idx, len(cats_maps[f]) - 1))
                out[f] = cats_maps[f][idx]
            else:
                out[f] = float(arr_1d[i])
        return out
    def bb_for_lime(X: np.ndarray):
        recs = [decode_lime_input(row) for row in X]
        df_tmp = pd.DataFrame(recs)[features]
        proba = black_box.predict_proba(df_tmp)[:, 1]
        return np.vstack([1 - proba, proba]).T
    cat_idx = [features.index(c) for c in cat_cols]
    cat_names = {features.index(c): cats_maps[c] for c in cat_cols}
    explainer = LimeTabularExplainer(
        training_data=train_np,
        feature_names=features,
        class_names=[str(c) for c in sorted(np.unique(splits.train_df[target]))],
        categorical_features=cat_idx,
        categorical_names=cat_names,
        discretize_continuous=True,
        mode='classification',
        random_state=random_state  
    )
    x0_enc = np.array([
        (cats_maps[f].index(x0[f]) if f in cat_cols else float(x0[f]))
        for f in features
    ], dtype=float)
    lime_exp = explainer.explain_instance(
        data_row=x0_enc,
        predict_fn=bb_for_lime,
        num_features=len(features),
        top_labels=1,
        num_samples=n_perturbations
    )
    pred1 = float(black_box.predict_proba(pd.DataFrame([x0]))[:, 1][0])
    label_to_use = 1 if pred1 >= 0.5 else 0
    pairs = lime_exp.as_list(label=label_to_use)
    pairs_df = pd.DataFrame(pairs, columns=['feature','weight'])
    imp = postprocess_lime_imp_for_x0(pairs_df, x0)
    if top_features is not None:
        imp = imp.head(top_features)
    return imp


def _build_lime_cats_maps(train_df: pd.DataFrame, cat_cols: list, extra: Optional[pd.DataFrame] = None) -> dict:
    cats_maps = {}
    for c in cat_cols:
        s = train_df[c].astype(str).str.strip()
        if extra is not None:
            s = pd.concat([s, extra[c].astype(str).str.strip()], ignore_index=True)
        cats_maps[c] = s.astype('category').cat.categories.tolist()
    return cats_maps

def _encode_df_for_lime(df_in: pd.DataFrame, num_cols: list, cat_cols: list, cats_maps: dict) -> np.ndarray:
    df = df_in.copy()
    for c in cat_cols:
        df[c] = df[c].astype(str).str.strip()
        df[c] = df[c].apply(lambda v: cats_maps[c].index(v) if v in cats_maps[c] else 0)
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(df_in[c]).astype(float)
    return df[num_cols + cat_cols].values.astype(float)

def _lime_distance_euclid_num_hamming_cat(
    x0_row: pd.Series,
    neighborhood: pd.DataFrame,
    train_df: pd.DataFrame,
    num_cols: list,
    cat_cols: list
) -> np.ndarray:

    n = len(neighborhood)

    if len(num_cols) > 0:
        neigh_num = neighborhood[num_cols].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
        x0_num = pd.to_numeric(x0_row[num_cols], errors="coerce").values.astype(np.float64)

        sigma = train_df[num_cols].apply(pd.to_numeric, errors="coerce").std().replace(0, 1.0).values.astype(np.float64)

        nan_mask = np.isnan(neigh_num)
        if nan_mask.any():
            neigh_num[nan_mask] = np.take(x0_num, np.where(nan_mask)[1])
        num_scaled = (neigh_num - x0_num) / sigma  
        num_sq = (num_scaled ** 2).sum(axis=1).astype(np.float64) 
    else:
        num_sq = np.zeros(n, dtype=np.float64)

    if len(cat_cols) > 0:
        mats = []
        for c in cat_cols:
            v = neighborhood[c].astype(str).str.strip().values
            v0 = str(x0_row[c]).strip()
            mats.append((v != v0).astype(np.float64))  
        cat_mat = np.column_stack(mats).astype(np.float64)  
        cat_sum = cat_mat.sum(axis=1).astype(np.float64)    
    else:
        cat_sum = np.zeros(n, dtype=np.float64)

    dist = np.sqrt(num_sq + cat_sum).astype(np.float64)
    return dist


def _to_interpretable_binary(neigh_df: pd.DataFrame, x0: pd.Series,
                             train_df: pd.DataFrame,
                             num_cols: list, cat_cols: list) -> np.ndarray:

    N = len(neigh_df)
    d = len(num_cols) + len(cat_cols)
    Z = np.zeros((N, d), dtype=np.float64)
    k = 0
    if len(num_cols) > 0:
        q25 = train_df[num_cols].quantile(0.25)
        q50 = train_df[num_cols].quantile(0.50)
        q75 = train_df[num_cols].quantile(0.75)
        for c in num_cols:
            edges = np.array([q25[c], q50[c], q75[c]], dtype=np.float64)

            x0v = float(pd.to_numeric(x0[c], errors='coerce'))
            x0_bin = int(np.digitize(x0v, edges, right=False))
            v = pd.to_numeric(neigh_df[c], errors='coerce').fillna(x0v).astype(float).values
            bins = np.digitize(v, edges, right=False).astype(int)
            Z[:, k] = (bins == x0_bin).astype(np.float64)
            k += 1

    for c in cat_cols:
        v = neigh_df[c].astype(str).str.strip().values
        x0v = str(x0[c]).strip()
        Z[:, k] = (v == x0v).astype(np.float64)
        k += 1
    return Z

def lime_explain_with_llm_neighborhood(
    splits, black_box: Pipeline, x0: pd.Series, neigh_df: pd.DataFrame,
    top_features: Optional[int] = None, random_state: int = 0
) -> pd.DataFrame:
    if not Has_Lime:
        raise RuntimeError("lime is not installed. Run `pip install lime`.")

    train_df = splits.train_df.copy()

    for c in cat_cols:
        train_df[c] = train_df[c].astype(str).str.strip()
        if c in neigh_df.columns:
            neigh_df[c] = neigh_df[c].astype(str).str.strip()
        if c in x0.index:
            x0[c] = str(x0[c]).strip()

    extra_union = pd.concat([neigh_df[features], pd.DataFrame([x0[features]])], ignore_index=True)
    cats_maps = _build_lime_cats_maps(train_df[features], cat_cols, extra=extra_union)

    train_np = _encode_df_for_lime(train_df[features], num_cols, cat_cols, cats_maps)
    x0_enc   = _encode_df_for_lime(pd.DataFrame([x0[features]]), num_cols, cat_cols, cats_maps)[0]
    neigh_enc= _encode_df_for_lime(neigh_df[features], num_cols, cat_cols, cats_maps)

    from lime.lime_tabular import LimeTabularExplainer
    cat_idx = [features.index(c) for c in cat_cols]
    cat_names = {features.index(c): cats_maps[c] for c in cat_cols}
    explainer = LimeTabularExplainer(
        training_data=train_np,
        feature_names=features,
        class_names=[str(c) for c in sorted(np.unique(splits.train_df[target]))],
        categorical_features=cat_idx if len(cat_idx)>0 else None,
        categorical_names=cat_names if len(cat_names)>0 else None,
        discretize_continuous=True,
        mode='classification',
        random_state=random_state
    )

    neigh_pred = black_box.predict_proba(neigh_df[features])
    distances  = _lime_distance_euclid_num_hamming_cat(
        x0_row=x0, neighborhood=neigh_df[features], train_df=train_df[features],
        num_cols=num_cols, cat_cols=cat_cols
    )
    base_proba = black_box.predict_proba(pd.DataFrame([x0[features]]))[0]
    label_to_use = int(np.argmax(base_proba))

    if hasattr(explainer, "explain_instance_with_data"):
        exp = explainer.explain_instance_with_data(
            x0_enc, neigh_enc, neigh_pred, distances,
            labels=[label_to_use], num_features=len(features)
        )
        pairs = exp.as_list(label=label_to_use)
        imp_raw = pd.DataFrame(pairs, columns=['feature', 'weight'])
        imp = postprocess_lime_imp_for_x0(imp_raw, x0) 
        if top_features is not None:
            imp = imp.head(top_features)
        return imp
    else:
        from lime.lime_base import LimeBase

        Z_nei = _to_interpretable_binary(
            neigh_df[features], x0, train_df[features],
            num_cols, cat_cols
        )
        Z = np.vstack([np.ones((1, len(features)), dtype=np.float64), Z_nei])
        Y = np.vstack([base_proba.reshape(1, -1), neigh_pred])
        D = np.concatenate([np.array([0.0], dtype=np.float64), distances.astype(np.float64)])

        kw = getattr(explainer, 'kernel_width', None)
        try:
            kw = float(kw) if kw is not None else float(np.sqrt(len(features)) * 0.75)
        except Exception:
            kw = float(np.sqrt(len(features)) * 0.75)

        def kernel_fn(distances):
            d = np.asarray(distances, dtype=np.float64)
            return np.sqrt(np.exp(-(d ** 2) / (kw ** 2)))

        lime_base = LimeBase(kernel_fn, random_state=random_state)
        result = lime_base.explain_instance_with_data(
            neighborhood_data=Z,
            neighborhood_labels=Y,
            distances=D,
            label=label_to_use,
            num_features=len(features),
            feature_selection='auto'
        )
        pairs = None

        if hasattr(result, "local_exp"):
            idx_pairs = result.local_exp[label_to_use]
            pairs = [(features[int(i)], float(w)) for i, w in idx_pairs]

        elif isinstance(result, tuple):
            exp_obj = next((x for x in result if hasattr(x, "local_exp")), None)
            if exp_obj is not None:
                idx_pairs = exp_obj.local_exp[label_to_use]
                pairs = [(features[int(i)], float(w)) for i, w in idx_pairs]
            else:
                candidate = None
                for x in result:
                    if isinstance(x, (list, tuple)) and len(x) > 0 and isinstance(x[0], (list, tuple)):
                        candidate = x
                        break
                if candidate is None and isinstance(result, (list, tuple)) and len(result) > 0:
                    candidate = result
                if candidate is None:
                    raise TypeError(f"Unsupported LIME return type: {type(result)}; tuple content types: {[type(x) for x in result]}")
                pairs = [(features[int(i)], float(w)) for i, w in candidate]

        else:
            raise TypeError(f"Unsupported LIME return type: {type(result)}")

        imp_raw = pd.DataFrame(pairs, columns=['feature', 'weight'])
        imp = postprocess_lime_imp_for_x0(imp_raw, x0)  
        if top_features is not None:
            imp = imp.head(top_features)
        return imp
    
def _rule_matches_x0(rule: str, x0: pd.Series) -> tuple[bool, str]:
    s = str(rule).strip()

    m = re.match(r'^([A-Za-z0-9_\-]+)\s*=\s*(.+)$', s)
    if m:
        f, v = m.group(1), m.group(2).strip().strip("'").strip('"')
        return (str(x0[f]).strip() == v, f)

    m = re.match(r'^([A-Za-z0-9_\-]+)\s*(<=|<|>=|>)\s*([-+]?\d+(\.\d+)?)$', s)
    if m:
        f, op, thr = m.group(1), m.group(2), float(m.group(3))
        xv = float(pd.to_numeric(x0[f], errors='coerce'))
        ok = (xv <= thr) if op=='<=' else (xv < thr) if op=='<' else (xv >= thr) if op=='>=' else (xv > thr)
        return (ok, f)

    m = re.match(r'^([-+]?\d+(\.\d+)?)\s*(<=|<)\s*([A-Za-z0-9_\-]+)\s*(<=|<)\s*([-+]?\d+(\.\d+)?)$', s)
    if m:
        lo, lop, f, rop, hi = float(m.group(1)), m.group(3), m.group(4), m.group(5), float(m.group(6))
        xv = float(pd.to_numeric(x0[f], errors='coerce'))
        left_ok  = (xv >= lo) if lop=='<=' else (xv >  lo)
        right_ok = (xv <= hi) if rop=='<=' else (xv <  hi)
        return (left_ok and right_ok, f)

    base = s.split()[0] if s else ""
    return (None, base)   

def postprocess_lime_imp_for_x0(imp_pairs_df: pd.DataFrame, x0: pd.Series) -> pd.DataFrame:
    rows = []
    for _, r in imp_pairs_df.iterrows():
        feat_str = str(r['feature'])
        w = float(r['weight'])
        ok, base = _rule_matches_x0(feat_str, x0)
        if ok is True:
            rows.append((base, w))       
        elif ok is None:
            rows.append((base, w))
    if not rows:
        return pd.DataFrame(columns=['feature','weight','abs_weight'])
    df = pd.DataFrame(rows, columns=['feature','weight'])
    df = df.groupby('feature', as_index=False)['weight'].sum()
    df['abs_weight'] = df['weight'].abs()
    df = df.sort_values('abs_weight', ascending=False).reset_index(drop=True)
    return df

def compute_mias_logreg(black_box: Pipeline, x0: pd.Series,
                        class_label: Optional[int] = None) -> pd.DataFrame:
    prep = black_box.named_steps["prep"]
    clf  = black_box.named_steps["clf"]  
    X0t  = prep.transform(pd.DataFrame([x0]))  
    names = prep.get_feature_names_out()      
    proba = black_box.predict_proba(pd.DataFrame([x0]))[0]
    c = int(np.argmax(proba)) if class_label is None else int(class_label)
    W = clf.coef_
    b = clf.intercept_
    if W.shape[0] == 1:  
        w_vec = W[0] if c == 1 else -W[0]
    else:                 
        w_vec = W[c]
    contrib = w_vec * X0t[0]
    base = []
    for n in names:
        if "__" in n:
            tail = n.split("__", 1)[1]
        else:
            tail = n
        if n.startswith("cat__"):
            base_name = tail.rsplit("_", 1)[0]  
        elif n.startswith("num__"):
            base_name = tail
        else:
            base_name = tail
        base.append(base_name)
    df = pd.DataFrame({"feature": base, "mias": contrib})
    mias_col = (df.groupby("feature", as_index=False)["mias"]
                  .sum()
                  .assign(abs_weight=lambda d: d["mias"].abs())
                  .sort_values("abs_weight", ascending=False)
                  .reset_index(drop=True))
    mias_col = mias_col.rename(columns={"mias": "weight"})
    return mias_col  

def topk_list(df_imp: pd.DataFrame, k: int) -> List[str]:
    return df_imp['feature'].head(k).tolist()


def feature_agreement(baseline_imp: pd.DataFrame, method_imp: pd.DataFrame, k: int) -> float:
    a = set(topk_list(baseline_imp, k))
    b = set(topk_list(method_imp, k))
    return float(len(a & b) / max(1, k))

def rank_agreement(mias_imp: pd.DataFrame, exp_imp: pd.DataFrame, k: int) -> float:

    mias_top = mias_imp['feature'].head(k).tolist()
    exp_top  = exp_imp['feature'].head(k).tolist()
    mias_rank = {f: i for i, f in enumerate(mias_top)}
    exp_rank  = {f: i for i, f in enumerate(exp_top)}
    if k <= 1:
        f0 = mias_top[0]
        return 1.0 if f0 in exp_rank else 0.0
    denom = float(k - 1)
    scores = []
    for f in mias_top:
        if f not in exp_rank:
            scores.append(0.0)  
        else:
            diff = abs(mias_rank[f] - exp_rank[f])
            scores.append(1.0 - diff / denom)
    return float(np.mean(scores)) if scores else float("nan")

def topk_set(df_imp: pd.DataFrame, k: int) -> set:
    return set(df_imp['feature'].head(k).tolist())

def mean_pairwise_jaccard(sets: List[set]) -> float:

    if sets is None or len(sets) < 2:
        return float('nan')
    vals = []
    for a, b in combinations(sets, 2):
        u = len(a | b)
        i = len(a & b)
        vals.append( (i / u) if u > 0 else 0.0 )
    return float(np.mean(vals)) if len(vals) > 0 else float('nan')

def stability_lime_baseline_at_n(
    *,
    splits,
    black_box,
    x0,
    k: int = 10,
    runs: int = 4,
    base_seed: int = 0,
    n_perturbations: int = 5000,
):
    top_sets = []
    for r in range(runs):
        seed_r = base_seed + r
        imp = lime_baseline_explain(
            splits=splits,
            black_box=black_box,
            x0=x0,
            top_features=None,
            random_state=seed_r,
            n_perturbations=n_perturbations, 
        )
        if imp is None or imp.empty:
            continue
        imp_sorted = imp.sort_values("abs_weight", ascending=False)
        take = min(k, len(imp_sorted))
        S = set(map(str, imp_sorted["feature"].head(take)))
        if len(S) > 0:
            top_sets.append(S)
    if len(top_sets) < 2:
        return float("nan")
    return mean_pairwise_jaccard(top_sets)

def stability_llm_lime(
    *,
    client,
    model: str,
    splits,
    black_box,
    x0: pd.Series,
    df_full: pd.DataFrame,
    n_samples: int = 24,
    k: int = 10,
    runs: int = 5,
    batch_size: int = 12,
    temperature: float = 0.4,
    top_p: float = 0.9,
    max_tokens: int = 16000,
    seed: int = 0,
    context: str,                 
    spec: Optional[DatasetSpec] = None,
    verbose: bool = True,
) -> Tuple[float, List[set]]:
    import numpy as np
    import pandas as pd

    if not context or not context.strip():
        raise ValueError("context is required but was empty. Please pass a non-empty context string.")

    spec = spec or ACTIVE_SPEC
    features = spec.features
    top_sets: List[set] = []

    for r in range(runs):
        neigh = generate_llm_neighborhood_batched(
            client=client, model=model, x0=x0, df_full=df_full,
            total_n=n_samples, batch_size=batch_size,
            temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed + r,
            context=context                        
        )

        if spec.target not in neigh.columns:
            if (spec.target in df_full.columns) and (x0.name in df_full.index):
                y0 = df_full.loc[x0.name, spec.target]
            neigh[spec.target] = y0

        if verbose:
            print(f"[Stability-LLM] round {r+1}/{runs}: got {len(neigh)} samples (target {n_samples})")

        if len(neigh) == 0 or not set(features).issubset(neigh.columns):
            if verbose:
                print(f"[Stability-LLM] round {r+1}: skipped (neighborhood invalid)")
            continue

        imp_llm = lime_explain_with_llm_neighborhood(
            splits=splits, black_box=black_box, x0=x0.copy(),
            neigh_df=neigh.copy(), top_features=None,
            random_state=seed + r
        )
        if imp_llm is None or imp_llm.empty or "feature" not in imp_llm.columns or "abs_weight" not in imp_llm.columns:
            if verbose:
                print(f"[Stability-LLM] round {r+1}: skipped (empty importance)")
            continue

        imp_sorted = imp_llm.sort_values("abs_weight", ascending=False)
        take = min(k, len(imp_sorted))
        S = set(map(str, imp_sorted["feature"].head(take)))
        if len(S) == 0:
            if verbose:
                print(f"[Stability-LLM] round {r+1}: skipped (empty top-set)")
            continue
        top_sets.append(S)

    if len(top_sets) < 2:
        if verbose:
            print(f"[Stability-LLM] not enough sets for Jaccard: {len(top_sets)} < 2")
        return float("nan"), top_sets

    jaccard_mean = mean_pairwise_jaccard(top_sets)
    if verbose:
        print(f"[Stability-LLM] n={n_samples} runs={runs}  Jaccard(mean)={jaccard_mean:.3f}")
    return jaccard_mean, top_sets
