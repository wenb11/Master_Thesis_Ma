import os, json, argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import traceback
import sys
import time
from contextlib import ExitStack, redirect_stdout, redirect_stderr, contextmanager
from dotenv import load_dotenv
from openai import OpenAI

from llm_lime import (
    categorical_preferences, compute_mias_logreg, split_data, train_logreg, train_xgb_blackbox, evaluate_blackbox,
    lime_baseline_explain, lime_explain_with_llm_neighborhood, feature_agreement, rank_agreement, stability_llm_lime, load_dataset, DATASET_REGISTRY,
    generate_llm_neighborhood_batched, stability_lime_baseline_at_n
)


@contextmanager
def step_timer(timings: list, name: str):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        t1 = time.perf_counter()
        sec = round(t1 - t0, 6)
        timings.append({"step": name, "seconds": sec})
        print(f"[Timing] {name}: {sec:.6f}s") 

def save_timings(timings: list, outdir: str, filename: str = "timings"):
    import json, csv, os
    os.makedirs(outdir, exist_ok=True)
    json_path = os.path.join(outdir, f"{filename}.json")
    csv_path  = os.path.join(outdir, f"{filename}.csv")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(timings, f, ensure_ascii=False, indent=2)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["step","seconds"])
        w.writeheader()
        for r in timings:
            w.writerow(r)
    print(f"[Timing] saved to: {json_path} and {csv_path}")

class _TeeStream:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()
    def flush(self):
        for s in self.streams:
            s.flush()

class TerminalCapture:
    def __init__(self, out_fp, err_fp):
        self.out_fp = out_fp
        self.err_fp = err_fp
        self._stack = ExitStack()
        self._out_file = None
        self._err_file = None
    def __enter__(self):
        os.makedirs(os.path.dirname(self.out_fp), exist_ok=True)
        self._out_file = open(self.out_fp, "w", buffering=1, encoding="utf-8")
        self._err_file = open(self.err_fp, "w", buffering=1, encoding="utf-8")
        self._stack.enter_context(redirect_stdout(_TeeStream(sys.stdout, self._out_file)))
        self._stack.enter_context(redirect_stderr(_TeeStream(sys.stderr, self._err_file)))
        return self
    def __exit__(self, exc_type, exc, tb):
        self._stack.close()
        if self._out_file: self._out_file.close()
        if self._err_file: self._err_file.close()

import collections, math

def _agg_push(store: dict, method: str, row: dict):
    bucket = store.setdefault(method, collections.defaultdict(list))
    for k,v in row.items():
        if k == "method": 
            continue
        if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
            continue
        bucket[k].append(float(v))

def _agg_to_dataframe(store: dict, order=None, metrics=None):
    rows = []
    methods = order or list(store.keys())
    for m in methods:
        if m not in store: 
            continue
        d = store[m]
        keys = metrics or list(d.keys())
        out = {"method": m}
        for k in keys:
            arr = d.get(k, [])
            if len(arr) == 0:
                out[f"{k}-mean"] = float("nan")
                out[f"{k}-std"]  = float("nan")
                out[f"{k}-n"]    = 0
            else:
                out[f"{k}-mean"] = float(np.mean(arr))
                out[f"{k}-std"]  = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
                out[f"{k}-n"]    = len(arr)
        rows.append(out)
    return pd.DataFrame(rows)

def _parse_dataset_sizes(arg: str):
    out = []
    for tok in [t.strip() for t in arg.split(",") if t.strip()]:
        if tok.lower() == "full":
            out.append(("full", None))
        else:
            try:
                n = int(tok)
                assert n > 0
                out.append((tok, n))
            except Exception:
                raise ValueError(f"--dataset_sizes warning: {tok}")
    return out


def stratified_take_n(df: pd.DataFrame, target_col: str, n: int, seed: int = 0) -> pd.DataFrame:

    rng = np.random.default_rng(seed)
    vc = df[target_col].value_counts(normalize=False)
    if n >= len(df):
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    probs = vc / vc.sum()
    raw = (probs * n).to_dict()

    alloc = {k: int(np.floor(v)) for k, v in raw.items()}
    remain = n - sum(alloc.values())

    frac = sorted(((k, raw[k] - alloc[k]) for k in alloc), key=lambda x: x[1], reverse=True)
    i = 0
    while remain > 0 and i < len(frac):
        k = frac[i][0]
        if alloc[k] < vc[k]:
            alloc[k] += 1
            remain -= 1
        i += 1
        if i == len(frac) and remain > 0:
            i = 0 

    for k in list(alloc.keys()):
        alloc[k] = min(alloc[k], int(vc[k]))

    total = sum(alloc.values())
    if total < n:
        need = n - total
        room = [k for k in alloc if alloc[k] < int(vc[k])]
        j = 0
        while need > 0 and room:
            k = room[j % len(room)]
            if alloc[k] < int(vc[k]):
                alloc[k] += 1
                need -= 1
            j += 1

    parts = []
    for k, take in alloc.items():
        if take <= 0:
            continue
        block = df[df[target_col] == k]
        if take >= len(block):
            pick = block
        else:
            pick = block.sample(n=take, random_state=seed)
        parts.append(pick)

    df_sub = pd.concat(parts, axis=0).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df_sub

rows = []
pgi_rows = []   
llm_cache = {}
def main(args):
    load_dotenv()
    os.makedirs(args.outdir, exist_ok=True)

    sizes = [int(s.strip()) for s in args.llm_sample_sizes.split(",") if s.strip()]

    lime_ns = [int(s.strip()) for s in args.lime_ns.split(",") if s.strip()]

    df, spec = load_dataset(args.dataset, args.data_path)
    sizes_plan = _parse_dataset_sizes(args.dataset_sizes)
    for tag, n_total in sizes_plan:
        df_use = df.copy() if n_total is None else stratified_take_n(df, spec.target, n_total, seed=args.seed)
        print(f"\n Dataset size: {tag} (rows={len(df_use)})")
        print(df_use[spec.target].value_counts(normalize=True).rename("ratio").to_string())
        sub_out = os.path.join(args.outdir, f"size_{tag}")
        os.makedirs(sub_out, exist_ok=True)
        splits = split_data(df_use, seed=args.seed)  
        X_train, y_train = splits.train_df[spec.features], splits.train_df[spec.target]
        X_val,   y_val   = splits.val_df[spec.features],   splits.val_df[spec.target]
        X_test,  y_test  = splits.test_df[spec.features],  splits.test_df[spec.target]
        cat_prefs = categorical_preferences(df_use, spec.cat_cols, top_k=5)
        timings_global = []  
        with step_timer(timings_global, "BlackBox/train"):
            if args.blackbox == "logreg":
                black_box = train_logreg(X_train, y_train, random_state=args.seed)
            else:
                black_box = train_xgb_blackbox(X_train, y_train, random_state=args.seed)

        val_metrics = evaluate_blackbox(black_box, X_val, y_val)
        test_metrics = evaluate_blackbox(black_box, X_test, y_test)
        print("[BlackBox] Val:", val_metrics, " Test:", test_metrics)

        if 0 <= args.index < len(X_test):
            idx = int(args.index)
        else:
            rng = np.random.default_rng(args.seed) 
            idx = int(rng.integers(low=0, high=len(X_test)))
        x0 = X_test.iloc[idx].copy()
        with open(os.path.join(sub_out, "x0_instance.json"), "w", encoding="utf-8") as f:
            json.dump(x0.to_dict(), f, ensure_ascii=False, indent=2)
        print(f"[x0] fixed test iloc index: {idx}")

        client = OpenAI(
            base_url=os.getenv("INTERWEB_HOST", "https://interweb.l3s.uni-hannover.de/v1"),
            api_key=os.getenv("INTERWEB_APIKEY"),
        )
        print("[LLM model]", args.model)

        agg_scores = {}
        if args.blackbox == "logreg":
            mias = compute_mias_logreg(black_box, x0)
            print("[MIAS] top features:\n", mias.head(args.topk).to_string(index=False))

        for rep in range(args.eval_repeats):
            seed_r = args.seed + rep  
            run_dir = os.path.join(sub_out, f"run_{rep+1}")
            os.makedirs(run_dir, exist_ok=True)
            print(f"\n---- Repeat {rep+1}/{args.eval_repeats}  (seed_r={seed_r}) ----")
            timings = []  
            rows_local = []

            if args.blackbox == "logreg":  
                for n in lime_ns:
                    try:
                        with step_timer(timings, f"LIME-{n}/explain"):
                            imp_lime_n = lime_baseline_explain(
                                splits=splits, black_box=black_box, x0=x0,
                                top_features=None, random_state=seed_r, n_perturbations=n
                            )
                        print(f"[LIME baseline n={n}] top features:\n",
                            imp_lime_n.head(args.topk).to_string(index=False))

                        from scipy.stats import spearmanr
                        def compute_spearman(df1, df2, use_abs=True, min_overlap=2):
                            try:
                                for df in [df1, df2]:
                                    if not isinstance(df, pd.DataFrame) or len(df) == 0:
                                        return float('nan')
                                    if 'feature' not in df.columns:
                                        raise ValueError("Missing 'feature' column")
                                        

                                col = 'abs_weight' if use_abs else 'weight'
                                for df in [df1, df2]:
                                    if col not in df.columns and 'abs_weight' in df.columns:
                                        col = 'abs_weight'
                                    if col not in df.columns:
                                        raise ValueError(f"Missing weight column: {col}")
                                
                                common_features = sorted(set(df1['feature']) & set(df2['feature']))
                                if len(common_features) < min_overlap:
                                    return float('nan')
                                    
                                weights1 = [float(df1[df1['feature'] == f][col].iloc[0]) for f in common_features]
                                weights2 = [float(df2[df2['feature'] == f][col].iloc[0]) for f in common_features]
                                
                                corr, _ = spearmanr(weights1, weights2, nan_policy='omit')
                                return float(corr)
                                
                            except Exception as e:
                                print(f"Spearman computation failed: {str(e)}")
                                return float('nan')

                        fa_b  = feature_agreement(mias, imp_lime_n, args.topk)
                        ra_b  = rank_agreement(mias, imp_lime_n, args.topk)
                        sp_b  = compute_spearman(mias, imp_lime_n, use_abs=True)

                        row_b = {"method": f"LIME-{n}", "FA": fa_b, "RA": ra_b, "Spearman": sp_b}
                        rows_local.append(row_b)
                        _agg_push(agg_scores, row_b["method"], row_b)

                    except Exception as e:
                        print(f"[LIME baseline n={n}] skipped:", e)

            for n in sizes:
                try:
                    with step_timer(timings, f"LLM-{n}/total"):
                        with step_timer(timings, f"LLM-{n}/generate"):
                            neigh_llm_n = generate_llm_neighborhood_batched(
                                client=client, model=args.model, x0=x0, df_full=df_use,
                                total_n=n, batch_size=12, temperature=args.temperature,
                                top_p=0.9, max_tokens=16000, seed=seed_r, context=args.context,
                                save_dir=run_dir, example_rows=args.prompt_example_rows
                            )
                        print(f"[LLM-batched] generated {len(neigh_llm_n)} samples for total n={n}")

                        if spec.target not in neigh_llm_n.columns:
                            if (x0.name in df_use.index) and (spec.target in df_use.columns):
                                neigh_llm_n[spec.target] = df_use.loc[x0.name, spec.target]
                            else:
                                raise ValueError(f"Neighbors missing target '{spec.target}' and cannot infer from df_use/x0")

                        else:
                            pass
                        with step_timer(timings, f"LLM-{n}/explain"):
                            imp_llm_lime_n = lime_explain_with_llm_neighborhood(
                                splits=splits, black_box=black_box, x0=x0.copy(),
                                neigh_df=neigh_llm_n.copy(), top_features=None, random_state=seed_r
                            )
                    print(f"[LIME on LLM-neighborhood n={n}] top features:\n",
                        imp_llm_lime_n.head(args.topk).to_string(index=False))

                    if args.blackbox == "logreg":
                        fa_n = feature_agreement(mias, imp_llm_lime_n, args.topk)
                        ra_n = rank_agreement(mias, imp_llm_lime_n, args.topk)
                        sp_n = compute_spearman(mias, imp_llm_lime_n, use_abs=True)
                        row_n = {"method": f"LLM-{n}", "FA": fa_n, "RA": ra_n, "Spearman": sp_n}
                        rows_local.append(row_n)
                        _agg_push(agg_scores, row_n["method"], row_n)
                except Exception as e:
                    print(f"[LLM n={n}] skipped:", e)

            if len(rows_local) > 0:
                df_scores = pd.DataFrame(rows_local)
                df_scores.to_csv(os.path.join(run_dir, "mias_compare_llm_sizes.csv"), index=False)

            stab_rows = []

            for n_lime in [12, 24, 36, 48, 5000]:
                try:
                    stab_ln = stability_lime_baseline_at_n(
                        splits=splits,
                        black_box=black_box,
                        x0=x0,
                        k=args.topk,
                        runs=args.stab_runs,
                        base_seed=seed_r,     
                        n_perturbations=n_lime
                    )
                    method_name = f"LIME-{n_lime}"
                    stab_rows.append({"method": method_name, "stability": stab_ln})
                    _agg_push(agg_scores, method_name, {"stability": stab_ln})
                except Exception as e:
                    print(f"[Stability-Jaccard] {method_name} skipped:", e)

            for n in sizes:
                try:
                    stab_n, _ = stability_llm_lime(
                        client=client, model=args.model, splits=splits, black_box=black_box,
                        x0=x0, df_full=df_use, n_samples=n, k=args.topk, runs=args.stab_runs, batch_size=12,
                        temperature=args.temperature, seed=seed_r, spec=spec, verbose=True,
                        context=args.context,
                    )
                    method_name = f"LLM-{n}"
                    stab_rows.append({"method": method_name, "stability": stab_n})
                    _agg_push(agg_scores, method_name, {"stability": stab_n})
                except Exception as e:
                    print(f"[Stability-Jaccard] LLM-{n} skipped:", e)

            if len(stab_rows) > 0:
                pd.DataFrame(stab_rows).to_csv(os.path.join(run_dir, "stability_jaccard.csv"), index=False)


        all_methods = sorted({m for m in agg_scores.keys() if m.startswith("LIME-")}) \
                    + sorted({m for m in agg_scores.keys() if m.startswith("LLM-")},
                             key=lambda s: int(s.split("-")[1]) if s.split("-")[1].isdigit() else 999)

        df_mean = _agg_to_dataframe(
            agg_scores, order=all_methods,
            metrics=["FA", "RA", "Spearman", "stability"]
        )
        df_mean.to_csv(os.path.join(sub_out, "summary_fa_ra_spearman_stability_mean.csv"), index=False)
        print("\n[Summary Mean (FA/RA/Spearman/Stability)]\n", df_mean.to_string(index=False))

        try:
            plt.figure(figsize=(13,6))
            x = np.arange(len(df_mean))
            w = 0.18
            def _bar(ax, offs, col, label):
                mu = df_mean[f"{col}-mean"].values
                sd = df_mean[f"{col}-std"].values
                ax.bar(x + offs, mu, width=w, label=label, yerr=sd, capsize=4)
            ax = plt.gca()
            _bar(ax, -1.5*w, "FA", "FA")
            _bar(ax, -0.5*w, "RA", "RA")
            _bar(ax,  0.5*w, "Spearman", "Spearman")
            if "stability-mean" in df_mean.columns:
                _bar(ax,  1.5*w, "stability", "Stability (Jaccard)")
            ax.set_xticks(x); ax.set_xticklabels(df_mean["method"].tolist(), rotation=20)
            ax.set_ylabel("Score"); ax.set_title(f"Adult: FA/RA/Spearman/Stability Mean over {args.eval_repeats} runs")
            ax.legend()
            fig_bar = os.path.join(sub_out, "mias_fa_ra_spearman_stability_mean.png")
            plt.tight_layout(); plt.savefig(fig_bar, bbox_inches="tight", dpi=160); plt.close()
            print("[Figure] Mean bar saved to:", fig_bar)
        except Exception as e:
            print("[Figure] mean bar failed:", e)




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # adult

    parser.add_argument("--dataset", type=str, default="adult",
                    help=f"Dataset name. Available: {','.join(sorted(['adult']))} (extendable)")
    parser.add_argument("--data_path", type=str, default="adult.data")
    parser.add_argument(
    "--context", type=str, default="This is the Adult Income dataset. Leverage your knowledge about income prediction to generate realistic neighbors around x that preserve plausible relationships.",
    help="Add a description about the dataset."
    )

    # # diabetes
    # parser.add_argument("--dataset", type=str, default="diabetes",
    #                 help=f"Dataset name. Available: {','.join(sorted(['diabetes']))} (extendable)")
    # parser.add_argument("--data_path", type=str, default="diabetes.csv")
    # parser.add_argument(
    # "--context", type=str, default="This is the Kaggle Pima Indians Diabetes dataset. Leverage your medical knowledge about Diabetes to generate realistic neighbors around x that preserve plausible clinical relationships.",
    # help="Add a description about the dataset."
    # )

    # marketing
    # parser.add_argument("--dataset", type=str, default="marketing",
    #                 help=f"Dataset name. Available: {','.join(sorted(['marketing']))} (extendable)")
    # parser.add_argument("--data_path", type=str, default="marketing.csv")
    # parser.add_argument(
    # "--context", type=str, default="This data relates to direct marketing campaigns by a Portuguese banking institution. These campaigns primarily involve phone calls. Often, multiple calls are required to determine whether a product (bank term deposit) will be ordered (yes) or not (no). Use your knowledge of economics to generate realistic neighbors around x, preserving plausible relationships.",
    # help="Add a description about the dataset."
    # )

    # cancer
    # parser.add_argument("--dataset", type=str, default="cancer",
    #                 help=f"Dataset name. Available: {','.join(sorted(['cancer']))} (extendable)")
    # parser.add_argument("--data_path", type=str, default="cancer.data")
    # parser.add_argument(
    # "--context", type=str, default="This is the UCI Breast Cancer dataset. Leverage your medical knowledge about cancer to generate realistic neighbors around x that preserve plausible clinical relationships.",
    # help="Add a description about the dataset."
    # )

    # churn
    # parser.add_argument("--dataset", type=str, default="churn",
    #                 help=f"Dataset name. Available: {','.join(sorted(['churn']))} (extendable)")
    # parser.add_argument("--data_path", type=str, default="churn.csv")
    # parser.add_argument(
    # "--context", type=str, default="This is the Telco Customer Churn dataset. Leverage your knowledge about customer behavior to generate realistic neighbors around x that preserve plausible relationships.This data records residential customers of a telecom operator. Each row describes demographics, subscribed services (phone, internet, add-ons like OnlineSecurity/OnlineBackup/DeviceProtection/StreamingTV/StreamingMovies), billing method, contract type, tenure, monthly and total charges, and whether the customer churned. Generate realistic neighbors around x while keeping the churn label fixed. Preserve domain-plausible relations. Respect feature types and valid value ranges; do not copy example rows.",
    # help="Add a description about the dataset."
    # )

    # blood
    # parser.add_argument("--dataset", type=str, default="blood", 
    #                     help=f"Dataset name. Available: {','.join(sorted(['blood']))} (extendable)")
    # parser.add_argument("--data_path", type=str, default="blood.csv")
    # parser.add_argument(
    # "--context", type=str,default=("This dataset contains donation behavior from a blood transfusion service center. Each row has Recency (months since last donation), Frequency (total donations), Monetary (c.c. blood donated), and Time (months since first donation). Generate realistic neighbors around x that preserve plausible behavioral and temporal patterns while keeping the target label (Class) identical to x."),
    # help="Add a description about the dataset."
    # )

    # heart
    # parser.add_argument("--dataset", type=str, default="heart", help=f"Dataset name. Available: {','.join(sorted(['heart']))} (extendable)")
    # parser.add_argument("--data_path", type=str, default="heart health.csv")
    # parser.add_argument("--context", type=str,
    #     default=("This dataset contains demographic, lifestyle, and clinical measurements related to heart health. Columns include Age, Gender, anthropometrics (Height/Weight), blood pressure, cholesterol, glucose, smoking status, and weekly exercise hours. Generate realistic neighbors around x that preserve plausible physiological relationships and trends while keeping the target label (Heart Attack) identical to x."),
    #     help="Add a description about the dataset."
    # )

    parser.add_argument("--prompt_example_rows", type=int, default=3,
    help="How many real rows to show in the prompt as examples; set 0 to disable.")
    parser.add_argument("--index", type=int, default=-1, help="Index of instance in test set to explain")
    parser.add_argument("--llm_sample_sizes", type=str, default="12,24,36,48",
                    help="Comma-separated LLM neighborhood sizes, e.g. 12,24,36,48")
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    # llama3.1:8b gemma3:27b  deepseek-r1:32b llama3.3:70b gpt-4o-mini gpt-4o gpt-4.1 gpt-4.1-mini gpt-5 gpt-5-mini gpt-5-nano
    parser.add_argument("--temperature", type=float, default=1)
    parser.add_argument("--seed", type=int, default=64)
    parser.add_argument("--blackbox", type=str, default="logreg",
                    choices=["logreg","xgb"], help="choose model for MIAS")
    parser.add_argument("--outdir", type=str, default="./outputs")
    parser.add_argument("--topk", type=int, default=5, help="Top-k features for curves/ranks")
    # parser.add_argument("--repeats", type=int, default=3, help="Stability runs")
    parser.add_argument("--stab_runs", type=int, default=4, help="Stability repeats for Jaccard (e.g., 10)")
    parser.add_argument("--lime_ns", type=str, default="12,24,36,48,5000",
                    help="Comma-separated num_samples for LIME baseline, e.g. 12,24,36,48,5000")

    parser.add_argument("--dataset_sizes", type=str, default="full,200,100,50",
    help="Comma-separated list of dataset sizes, e.g. 'full,200,100,50'. 'full' means using the entire dataset, others are target total sample sizes (stratified sampling)."
    )
    parser.add_argument("--eval_repeats", type=int, default=5,
                    help="repeats of full evaluation")


    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    out_fp = os.path.join(args.outdir, "terminal.log")
    err_fp = os.path.join(args.outdir, "terminal.err")
    with TerminalCapture(out_fp, err_fp):
        main(args)