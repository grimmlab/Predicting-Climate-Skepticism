import utils
import joblib
import pathlib
import pandas as pd
import shap
import numpy as np
import statistics
import itertools

def run(DEPENDENT_VARIABLES: list, EXPERIMENTS: list, seeds: int, best_model_name: str):


    for dependent_variable in DEPENDENT_VARIABLES:

        for experiment in EXPERIMENTS:

            save_dir_logistic_regression = pathlib.Path(f"results/logistic_regression/{dependent_variable}/{experiment}/")

            mean_coefs = pd.DataFrame()

            for seed in range(seeds):

                final_model = joblib.load(save_dir_logistic_regression.joinpath(f"{str(seed)}/model"))
                coef_df = pd.DataFrame(
                    final_model.model.coef_,
                    columns=final_model.model.feature_names_in_,  # note the trailing underscore
                    index=final_model.model.classes_
                )
                mean_coefs = pd.concat([mean_coefs, coef_df])

            grouped = mean_coefs.groupby(level=0)

            std_coefs = grouped.std(numeric_only=True)
            mean_coefs = grouped.mean(numeric_only=True)

            std_coefs.to_csv(save_dir_logistic_regression.joinpath("std_coefs.csv"))
            mean_coefs.to_csv(save_dir_logistic_regression.joinpath("mean_coefs.csv"))


    for dependent_variable in DEPENDENT_VARIABLES:

        for experiment in EXPERIMENTS:

            save_dir_best_model = pathlib.Path(f"results/{best_model_name}/{dependent_variable}/{experiment}/")

            all_shap_values = []
            all_base_values = []
            all_data = []

            all_file_ranks = []

            for seed in range(seeds):

                train_val = pd.read_csv(save_dir_best_model.joinpath(f"{seed}/train_val.csv"))
                test = pd.read_csv(save_dir_best_model.joinpath(f"{seed}/test.csv"))
                pathlib.Path.unlink(save_dir_best_model.joinpath(f"{seed}/train_val.csv"))
                pathlib.Path.unlink(save_dir_best_model.joinpath(f"{seed}/test.csv"))

                final_model = joblib.load(save_dir_best_model.joinpath(f"{str(seed)}/model"))
                shap_values = utils.compute_shap(final_model=final_model, train_val=train_val, test=test,dependent_variable=dependent_variable)

                # Calculate rank for this specific file (1 = most important)
                mean_abs_single = np.mean(np.abs(shap_values.values), axis=0)
                file_rank = pd.Series(mean_abs_single).rank(ascending=False, method='min').values
                all_file_ranks.append(file_rank)

                all_shap_values.extend(shap_values.values)
                all_base_values.extend(shap_values.base_values)
                all_data.extend(shap_values.data)
                feature_names = shap_values.feature_names

            big_shapvalues = shap.Explanation(
                values=np.vstack(all_shap_values),
                base_values=np.hstack(all_base_values),
                data=np.vstack(all_data),
                feature_names=feature_names,
            )

            joblib.dump(big_shapvalues, save_dir_best_model.joinpath("shapvalues.sav"))

            # Calculate final placement (rank)
            final_mean_abs = np.mean(np.abs(big_shapvalues.values), axis=0)
            final_ranks = pd.Series(final_mean_abs).rank(ascending=False, method="min").values

            all_file_ranks_arr = np.array(all_file_ranks)
            mean_placements = np.mean(all_file_ranks_arr, axis=0)

            # Calculate percentage of files where feature has the exact same rank as the final plot
            matches = (all_file_ranks_arr == final_ranks)
            match_percentages = np.mean(matches, axis=0) * 100

            df_placements = pd.DataFrame({
                'feature': feature_names,
                'mean_placement': mean_placements,
                'match_percentage': match_percentages
            }).sort_values(by='mean_placement')

            df_placements.to_csv(save_dir_best_model.joinpath('mean_feature_placements.csv'), index=False)

            # Define top-K threshold for feature ranking comparison
            TOP_K = max(1, len(final_ranks) * 0.5)

            final_top_k = set(np.where(final_ranks <= TOP_K)[0])

            # 1. Calculate Observed Mean Jaccard Overlap across seeds
            seed_jaccards = []
            for file_rank in all_file_ranks_arr:
                seed_top_k = set(np.where(file_rank <= TOP_K)[0])
                intersection = len(final_top_k.intersection(seed_top_k))
                union = len(final_top_k.union(seed_top_k))
                seed_jaccards.append(intersection / union if union > 0 else 0.0)

            mean_observed_jaccard = statistics.mean(seed_jaccards)

            # 2. Permutation Test for Jaccard Significance
            N_PERMUTATIONS = 1000
            perm_jaccard_scores = []
            np.random.seed(42)

            for _ in range(N_PERMUTATIONS):
                perm_seed_jaccards = []
                for file_rank in all_file_ranks_arr:
                    # Randomly permute the rank assignments to simulate random chance
                    perm_rank = np.random.permutation(file_rank)
                    perm_top_k = set(np.where(perm_rank <= TOP_K)[0])
                    intersection = len(final_top_k.intersection(perm_top_k))
                    union = len(final_top_k.union(perm_top_k))
                    perm_seed_jaccards.append(intersection / union if union > 0 else 0.0)
                perm_jaccard_scores.append(statistics.mean(perm_seed_jaccards))

            # Calculate empirical p-value
            p_value = np.mean(np.array(perm_jaccard_scores) >= mean_observed_jaccard)

            # Save results to disk
            jaccard_results = pd.DataFrame({
                'metric': ['mean_jaccard', 'p_value'],
                'value': [mean_observed_jaccard, p_value]
            })
            jaccard_results.to_csv(save_dir_best_model.joinpath('jaccard_permutation_test.csv'), index=False)


    # Spearman correlation and Jaccard overlap of features rankings between the outcomes

    N_PERMUTATIONS = 1000

    save_dir_outcomes_overlap = pathlib.Path(f"results/{best_model_name}/")

    for experiment in EXPERIMENTS:

        outcome_rankings = {}

        for dependent_variable in DEPENDENT_VARIABLES:

            file_path = save_dir_best_model.joinpath('mean_feature_placements.csv')
            if file_path.exists():
                df = pd.read_csv(file_path)
                # Map feature name to its mean placement/rank
                outcome_rankings[dependent_variable] = df.set_index('feature')['mean_placement']

        # Ensure all three outcomes exist for this experiment before correlating
        if len(outcome_rankings) == len(DEPENDENT_VARIABLES):
            # Combine into a DataFrame: rows are features, columns are the 3 outcomes
            df_combined = pd.DataFrame(outcome_rankings).dropna()

            # 1. Compute 3x3 Spearman correlation matrix between outcomes
            corr_matrix = df_combined.corr(method='spearman')
            corr_matrix.to_csv(save_dir_outcomes_overlap.joinpath(f'spearman_{experiment}.csv'))

            # 2. Compute pairwise Jaccard Overlap and Permutation Tests between Dependent Variables
            jaccard_results_list = []
            for dv1, dv2 in itertools.combinations(DEPENDENT_VARIABLES, 2):
                if dv1 in df_combined.columns and dv2 in df_combined.columns:
                    ranks1 = df_combined[dv1].values
                    ranks2 = df_combined[dv2].values

                    # Top-K indices (lowest mean placement values represent highest importance)
                    TOP_K = int(round(max(1, len(ranks1) * 0.5)))
                    top_k_indices_1 = set(np.argsort(ranks1)[:TOP_K])
                    top_k_indices_2 = set(np.argsort(ranks2)[:TOP_K])

                    intersection = len(top_k_indices_1.intersection(top_k_indices_2))
                    union = len(top_k_indices_1.union(top_k_indices_2))
                    observed_jaccard = intersection / union if union > 0 else 0.0

                    # Permutation test
                    np.random.seed(42)
                    perm_jaccards = []
                    for _ in range(N_PERMUTATIONS):
                        perm_ranks2 = np.random.permutation(ranks2)
                        perm_top_k_2 = set(np.argsort(perm_ranks2)[:TOP_K])

                        p_intersection = len(top_k_indices_1.intersection(perm_top_k_2))
                        p_union = len(top_k_indices_1.union(perm_top_k_2))
                        perm_jaccards.append(p_intersection / p_union if p_union > 0 else 0.0)

                    p_value = np.mean(np.array(perm_jaccards) >= observed_jaccard)

                    jaccard_results_list.append({
                        'dv1': dv1,
                        'dv2': dv2,
                        'top_k': TOP_K,
                        'mean_jaccard': observed_jaccard,
                        'p_value': p_value
                    })

            df_jaccard_out = pd.DataFrame(jaccard_results_list)
            df_jaccard_out.to_csv(save_dir_outcomes_overlap.joinpath(f'jaccard_outcomes_{experiment}.csv'), index=False)