import itertools
import pathlib

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import hypergeom

import utils

NON_OHE_EXACT = {
    "Religion Practice",
    "Education Level Other",
    "Migration Year Known",
    "Corporate Innovativeness NUTS2 Missing",
}

AUX_FLAG_PARENTS = {
    "Education Level Other": "Education Level",
    "Migration Year Known": "Year of Migration to NUTS2-Region",
    "Corporate Innovativeness NUTS2 Missing": "Corporate Innovativeness NUTS2",
}

OHE_PARENTS_LONGEST_FIRST = [
    "Country of School Enrollment",
    "School Enrollment Germany",
    "Country of Birth",
    "Born in Germany",
    "Marital Status",
    "NUTS2-Region",
    "Federal State",
    "Voting Poll",
    "Job Field",
    "Job",
    "Religion",
    "Gender",
]


def _parent_feature_name(col: str, collapse_aux_flags: bool = False) -> str:
    if collapse_aux_flags and col in AUX_FLAG_PARENTS:
        return AUX_FLAG_PARENTS[col]
    if col in NON_OHE_EXACT:
        return col
    for parent in OHE_PARENTS_LONGEST_FIRST:
        if col.startswith(parent + " "):
            return parent
    return col


def _aggregate_ohe_shap(
    values: np.ndarray,
    feature_names: list[str],
    collapse_aux_flags: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Sum signed SHAP values across each OHE parent group along feature axis=1."""
    groups: dict[str, list[int]] = {}
    for idx, col in enumerate(feature_names):
        parent = _parent_feature_name(col, collapse_aux_flags=collapse_aux_flags)
        groups.setdefault(parent, []).append(idx)

    agg_names = list(groups.keys())
    agg_slices = [np.sum(values[:, idxs, ...], axis=1) for idxs in groups.values()]
    agg_values = np.stack(agg_slices, axis=1)
    return agg_values, agg_names


def _mean_abs_importance(values: np.ndarray) -> np.ndarray:
    """Collapse sample (and class, if multiclass) axes into one score per feature."""
    if values.ndim == 3:
        return np.mean(np.abs(values), axis=(0, 2))
    return np.mean(np.abs(values), axis=0)


def _mean_pairwise_jaccard(top_k_bool: np.ndarray) -> float:
    n_seeds = top_k_bool.shape[0]
    if n_seeds < 2:
        return float("nan")
    counts = top_k_bool.sum(axis=1, keepdims=True).astype(float)
    inter = top_k_bool.astype(float) @ top_k_bool.astype(float).T
    union = counts + counts.T - inter
    iu = np.triu_indices(n_seeds, k=1)
    jaccards = np.divide(
        inter[iu], union[iu], out=np.zeros_like(inter[iu]), where=union[iu] > 0
    )
    return float(np.mean(jaccards))


def _benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    adj = np.minimum.accumulate((ranked * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


def _save_placements_and_stability(
    big_values: np.ndarray,
    all_file_ranks: list[np.ndarray],
    feature_names: list[str],
    save_dir_best: pathlib.Path,
    seeds: int,
    top_k_fraction: float,
    n_permutations: int,
    rng: np.random.Generator,
    suffix: str = "",
) -> None:
    final_mean_abs = _mean_abs_importance(big_values)
    final_ranks = (
        pd.Series(final_mean_abs).rank(ascending=False, method="min").values
    )

    all_file_ranks_arr = np.asarray(all_file_ranks)
    mean_placements = np.mean(all_file_ranks_arr, axis=0)
    std_placements = (
        np.std(all_file_ranks_arr, axis=0, ddof=1)
        if seeds > 1
        else np.full(len(feature_names), np.nan)
    )

    df_placements = pd.DataFrame(
        {
            "feature": feature_names,
            "final_mean_abs_shap": final_mean_abs,
            "final_rank": final_ranks,
            "mean_placement": mean_placements,
            "std_placement": std_placements,
        }
    ).sort_values(by="mean_placement")
    df_placements.to_csv(
        save_dir_best / f"mean_feature_placements{suffix}.csv", index=False
    )

    # Non-circular pairwise seed stability with randomized tie-breaking
    n_features = len(feature_names)
    top_k = max(1, int(np.floor(n_features * top_k_fraction)))
    obs_bool = np.zeros((seeds, n_features), dtype=bool)
    for idx, r in enumerate(all_file_ranks_arr):
        top_idx = np.lexsort((rng.random(n_features), r))[:top_k]
        obs_bool[idx, top_idx] = True

    if seeds >= 2:
        mean_obs_jaccard = _mean_pairwise_jaccard(obs_bool)
        perm_scores = np.empty(n_permutations)
        for i in range(n_permutations):
            perm_bool = np.array([rng.permutation(row) for row in obs_bool])
            perm_scores[i] = _mean_pairwise_jaccard(perm_bool)
        p_value = (1 + np.sum(perm_scores >= mean_obs_jaccard - 1e-12)) / (
            1 + n_permutations
        )
    else:
        mean_obs_jaccard = float("nan")
        p_value = float("nan")

    pd.DataFrame(
        {
            "metric": ["top_k", "mean_pairwise_jaccard", "p_value"],
            "value": [top_k, mean_obs_jaccard, p_value],
        }
    ).to_csv(save_dir_best / f"jaccard_permutation_test{suffix}.csv", index=False)


def _save_cross_outcome_comparisons(
    DEPENDENT_VARIABLES: list,
    EXPERIMENTS: list,
    save_dir_outcomes: pathlib.Path,
    top_k_fraction: float,
    rng: np.random.Generator,
    suffix: str = "",
) -> None:
    all_jaccard_rows = []

    for experiment in EXPERIMENTS:
        outcome_rankings = {}
        for dependent_variable in DEPENDENT_VARIABLES:
            file_path = (
                save_dir_outcomes
                / dependent_variable
                / experiment
                / f"mean_feature_placements{suffix}.csv"
            )
            if file_path.exists():
                df = pd.read_csv(file_path)
                outcome_rankings[dependent_variable] = df.set_index("feature")[
                    "mean_placement"
                ]

        if len(outcome_rankings) != len(DEPENDENT_VARIABLES):
            print(
                f"Skipping cross-outcome comparison ({suffix or 'raw'}) for {experiment}: "
                f"found {len(outcome_rankings)}/{len(DEPENDENT_VARIABLES)} outcomes."
            )
            continue

        df_raw = pd.DataFrame(outcome_rankings)
        df_combined = df_raw.dropna()
        dropped = sorted(set(df_raw.index) - set(df_combined.index))
        if dropped:
            print(
                f"Dropped unshared features ({suffix or 'raw'}) in {experiment}: {dropped}"
            )

        df_combined.corr(method="spearman").to_csv(
            save_dir_outcomes / f"spearman_{experiment}{suffix}.csv"
        )

        n_features = len(df_combined)
        top_k = max(1, int(np.floor(n_features * top_k_fraction)))

        for dv1, dv2 in itertools.combinations(DEPENDENT_VARIABLES, 2):
            ranks1 = df_combined[dv1].values
            ranks2 = df_combined[dv2].values

            top_1 = set(np.lexsort((rng.random(n_features), ranks1))[:top_k])
            top_2 = set(np.lexsort((rng.random(n_features), ranks2))[:top_k])
            overlap = len(top_1 & top_2)
            union = len(top_1 | top_2)
            obs_jaccard = overlap / union if union > 0 else 0.0
            p_value = float(hypergeom.sf(overlap - 1, n_features, top_k, top_k))

            all_jaccard_rows.append(
                {
                    "experiment": experiment,
                    "dv1": dv1,
                    "dv2": dv2,
                    "top_k": top_k,
                    "jaccard": obs_jaccard,
                    "p_value": p_value,
                }
            )

    if all_jaccard_rows:
        df_all = pd.DataFrame(all_jaccard_rows)
        df_all["p_value_fdr"] = _benjamini_hochberg(df_all["p_value"].values)
        for experiment, sub_df in df_all.groupby("experiment"):
            sub_df.drop(columns=["experiment"]).to_csv(
                save_dir_outcomes / f"jaccard_outcomes_{experiment}{suffix}.csv",
                index=False,
            )


def run(
    DEPENDENT_VARIABLES: list,
    EXPERIMENTS: list,
    seeds: int,
    best_model_name: str,
    top_k_fraction: float = 0.5,
    n_permutations: int = 1000,
    delete_splits: bool = True,
    aggregate_ohe: bool = True,
    collapse_aux_flags: bool = False,
):
    rng = np.random.default_rng(42)

    # 1. Logistic regression coefficients across seeds (descriptive summary only)
    for dependent_variable in DEPENDENT_VARIABLES:
        for experiment in EXPERIMENTS:
            save_dir_lr = pathlib.Path(
                f"results/logistic_regression/{dependent_variable}/{experiment}/"
            )
            coef_frames = []

            for seed in range(seeds):
                final_model = joblib.load(save_dir_lr / str(seed) / "model")
                est = final_model.model
                if hasattr(est, "named_steps"):
                    clf = est.named_steps["clf"]
                    columns = est.feature_names_in_
                else:
                    clf = est
                    columns = clf.feature_names_in_

                coef = clf.coef_
                index = (
                    [clf.classes_[1]]
                    if coef.shape[0] == 1 and len(clf.classes_) == 2
                    else clf.classes_
                )
                coef_frames.append(pd.DataFrame(coef, columns=columns, index=index))

            all_coefs = pd.concat(coef_frames)
            grouped = all_coefs.groupby(level=0)
            grouped.mean(numeric_only=True).to_csv(save_dir_lr / "mean_coefs.csv")
            grouped.std(numeric_only=True).to_csv(save_dir_lr / "std_coefs.csv")

    # 2. Best-model SHAP aggregation and within-outcome seed stability
    for dependent_variable in DEPENDENT_VARIABLES:
        for experiment in EXPERIMENTS:
            save_dir_best = pathlib.Path(
                f"results/{best_model_name}/{dependent_variable}/{experiment}/"
            )

            all_shap_values = []
            all_base_values = []
            all_data = []
            all_file_ranks = []
            all_grouped_file_ranks = []
            files_to_unlink = []
            feature_names = None
            grouped_feature_names = None

            for seed in range(seeds):
                train_val_path = save_dir_best / str(seed) / "train_val.csv"
                test_path = save_dir_best / str(seed) / "test.csv"
                train_val = pd.read_csv(train_val_path)
                test = pd.read_csv(test_path)
                final_model = joblib.load(save_dir_best / str(seed) / "model")

                shap_values = utils.compute_shap(
                    final_model=final_model,
                    train_val=train_val,
                    test=test,
                    dependent_variable=dependent_variable,
                )

                current_features = list(shap_values.feature_names)
                if feature_names is None:
                    feature_names = current_features
                elif current_features != feature_names:
                    raise ValueError(
                        f"Feature mismatch in {dependent_variable}/{experiment} seed {seed}."
                    )

                vals = np.asarray(shap_values.values)
                bv = np.asarray(shap_values.base_values)
                if vals.ndim == 3 and bv.ndim == 1:
                    bv = np.tile(bv, (vals.shape[0], 1))
                elif vals.ndim == 2 and bv.ndim == 0:
                    bv = np.full(vals.shape[0], bv)

                mean_abs_single = _mean_abs_importance(vals)
                file_rank = (
                    pd.Series(mean_abs_single).rank(ascending=False, method="min").values
                )
                all_file_ranks.append(file_rank)

                if aggregate_ohe:
                    agg_vals, current_agg_features = _aggregate_ohe_shap(
                        vals, current_features, collapse_aux_flags=collapse_aux_flags
                    )
                    if grouped_feature_names is None:
                        grouped_feature_names = current_agg_features
                    elif current_agg_features != grouped_feature_names:
                        raise ValueError(
                            f"Grouped feature mismatch in {dependent_variable}/{experiment} seed {seed}."
                        )
                    agg_mean_abs_single = _mean_abs_importance(agg_vals)
                    agg_file_rank = (
                        pd.Series(agg_mean_abs_single)
                        .rank(ascending=False, method="min")
                        .values
                    )
                    all_grouped_file_ranks.append(agg_file_rank)

                all_shap_values.append(vals)
                all_base_values.append(bv)
                all_data.append(np.asarray(shap_values.data))
                files_to_unlink.extend([train_val_path, test_path])

            # Keep unaggregated Explanation for category-level inspection / beeswarm plots
            big_shapvalues = shap.Explanation(
                values=np.concatenate(all_shap_values, axis=0),
                base_values=np.concatenate(all_base_values, axis=0),
                data=np.concatenate(all_data, axis=0),
                feature_names=feature_names,
            )
            joblib.dump(big_shapvalues, save_dir_best / "shapvalues.sav", compress=3)

            _save_placements_and_stability(
                big_values=big_shapvalues.values,
                all_file_ranks=all_file_ranks,
                feature_names=feature_names,
                save_dir_best=save_dir_best,
                seeds=seeds,
                top_k_fraction=top_k_fraction,
                n_permutations=n_permutations,
                rng=rng,
                suffix="",
            )

            if aggregate_ohe:
                big_agg_vals, big_agg_names = _aggregate_ohe_shap(
                    big_shapvalues.values,
                    feature_names,
                    collapse_aux_flags=collapse_aux_flags,
                )
                # data=None since aggregated categorical groups have no scalar value scale
                big_shapvalues_grouped = shap.Explanation(
                    values=big_agg_vals,
                    base_values=big_shapvalues.base_values,
                    data=None,
                    feature_names=big_agg_names,
                )
                joblib.dump(
                    big_shapvalues_grouped,
                    save_dir_best / "shapvalues_grouped.sav",
                    compress=3,
                )

                _save_placements_and_stability(
                    big_values=big_agg_vals,
                    all_file_ranks=all_grouped_file_ranks,
                    feature_names=big_agg_names,
                    save_dir_best=save_dir_best,
                    seeds=seeds,
                    top_k_fraction=top_k_fraction,
                    n_permutations=n_permutations,
                    rng=rng,
                    suffix="_grouped",
                )

            # Delete split CSVs only after all outputs for this run are safely written
            if delete_splits:
                for path in files_to_unlink:
                    if path.exists():
                        path.unlink()

    # 3. Cross-outcome Spearman correlation and exact Jaccard overlap
    if len(DEPENDENT_VARIABLES) < 2:
        return

    save_dir_outcomes = pathlib.Path(f"results/{best_model_name}/")
    _save_cross_outcome_comparisons(
        DEPENDENT_VARIABLES=DEPENDENT_VARIABLES,
        EXPERIMENTS=EXPERIMENTS,
        save_dir_outcomes=save_dir_outcomes,
        top_k_fraction=top_k_fraction,
        rng=rng,
        suffix="",
    )
    if aggregate_ohe:
        _save_cross_outcome_comparisons(
            DEPENDENT_VARIABLES=DEPENDENT_VARIABLES,
            EXPERIMENTS=EXPERIMENTS,
            save_dir_outcomes=save_dir_outcomes,
            top_k_fraction=top_k_fraction,
            rng=rng,
            suffix="_grouped",
        )