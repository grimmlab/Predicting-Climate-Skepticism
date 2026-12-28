import argparse

import pipeline_predictions
import pipeline_XAI
import pipeline_statistics

VALID_DVS = {"Trend", "Attribution", "Impact"}
VALID_FEATURESETS = {
    "DEMOGRAPHICS",
    "DISPOSITIONS",
    "CONVICTIONS",
    "CLIMATE_OPINION",
    "CLIMATE_POLICY",
    "CLIMATE_SUPPORT",
    "CLIMATE_ACTIONS",
}
VALID_SUBGROUPS = {
    "east_germany",
    "west_germany",
    "young_age",
    "old_age",
    "low_income",
    "high_income",
    "male",
    "female",
    "non_academics",
    "academics",
}


def validate_args(args: argparse.Namespace) -> None:
    if args.seeds < 1:
        raise ValueError(f"--seeds must be >= 1, got {args.seeds}.")
    if args.n_trials < 1:
        raise ValueError(f"--n_trials must be >= 1, got {args.n_trials}.")

    unknown_dvs = set(args.DEPENDENT_VARIABLES) - VALID_DVS
    if unknown_dvs:
        raise ValueError(
            f"Unknown dependent variable(s): {sorted(unknown_dvs)}. "
            f"Valid options: {sorted(VALID_DVS)}"
        )

    for exp in args.EXPERIMENTS:
        tokens = exp.split("#")
        unknown_tokens = set(tokens) - VALID_FEATURESETS - VALID_SUBGROUPS
        if unknown_tokens:
            raise ValueError(
                f"Unknown token(s) {sorted(unknown_tokens)} in experiment {exp!r}."
            )
        has_featureset = any(t in VALID_FEATURESETS for t in tokens)
        if not has_featureset:
            raise ValueError(f"Experiment {exp!r} contains no valid featureset.")
        has_subgroup = any(t in VALID_SUBGROUPS for t in tokens)
        if has_subgroup and "DEMOGRAPHICS" not in tokens:
            raise ValueError(
                f"Experiment {exp!r} uses a subgroup filter without 'DEMOGRAPHICS', "
                "which is required to load the subgroup filter columns."
            )

    if args.skip_predictions and not args.best_model_name:
        raise ValueError("--best_model_name is required when using --skip_predictions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-DV", "--DEPENDENT_VARIABLES", nargs="+", required=True)
    parser.add_argument("-E", "--EXPERIMENTS", nargs="+", required=True)
    parser.add_argument("-s", "--seeds", type=int, required=True)
    parser.add_argument("--n_trials", type=int, default=50)
    parser.add_argument(
        "--keep_splits",
        action="store_true",
        help="Keep train_val.csv and test.csv after SHAP computation.",
    )
    parser.add_argument(
        "--skip_predictions",
        action="store_true",
        help="Skip training and run only pipeline_XAI on existing results.",
    )
    parser.add_argument(
        "--best_model_name",
        type=str,
        default=None,
        choices=["logistic_regression", "xgboost"],
        help="Model to explain when using --skip_predictions.",
    )

    args = parser.parse_args()
    validate_args(args)

    if args.skip_predictions:
        best_model_name = args.best_model_name
    else:
        best_model_name = pipeline_predictions.run(
            DEPENDENT_VARIABLES=args.DEPENDENT_VARIABLES,
            EXPERIMENTS=args.EXPERIMENTS,
            seeds=args.seeds,
            n_trials=args.n_trials,
        )

    if not best_model_name:
        raise RuntimeError("No best_model_name was returned by pipeline_predictions.run().")

    pipeline_XAI.run(
        DEPENDENT_VARIABLES=args.DEPENDENT_VARIABLES,
        EXPERIMENTS=args.EXPERIMENTS,
        seeds=args.seeds,
        best_model_name=best_model_name,
        delete_splits=not args.keep_splits,
    )

    pipeline_statistics.run()

    # Example CLI arguments:
    # --seeds 10
    # --n_trials 50
    # --DEPENDENT_VARIABLES Trend Attribution Impact
    # --EXPERIMENTS
    #   DEMOGRAPHICS
    #   DISPOSITIONS
    #   CONVICTIONS
    #   CLIMATE_OPINION
    #   CLIMATE_POLICY
    #   CLIMATE_SUPPORT
    #   CLIMATE_ACTIONS
    #   "DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS"
    #   "CLIMATE_OPINION#CLIMATE_POLICY#CLIMATE_SUPPORT#CLIMATE_ACTIONS"
    #   "DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#CLIMATE_OPINION#CLIMATE_POLICY#CLIMATE_SUPPORT#CLIMATE_ACTIONS"
    #   "DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#east_germany"
    #   "DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#west_germany"
    #   "DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#young_age"
    #   "DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#old_age"
    #   "DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#low_income"
    #   "DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#high_income"
    #   "DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#male"
    #   "DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#female"
    #   "DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#non_academics"
    #   "DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#academics"