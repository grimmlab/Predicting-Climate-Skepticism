import pathlib
import shutil
import statistics

import pandas as pd

import optimizer
import utils


class bcolors:
    HEADER = '\033[95m'
    ENDC = '\033[0m'


def run(DEPENDENT_VARIABLES: list, EXPERIMENTS: list, seeds: int, n_trials: int = 50):
    models_to_optimize = ["logistic_regression", "xgboost"]

    best_mean_mcc_model = float("-inf")
    best_model_name = None

    for current_model_name in models_to_optimize:
        mccs_model = []

        for dependent_variable in DEPENDENT_VARIABLES:
            for experiment in EXPERIMENTS:
                mccs_experiment = []
                featuresets = experiment.split("#")

                save_dir = pathlib.Path(
                    f"results/{current_model_name}/{dependent_variable}/{experiment}/"
                )
                if save_dir.exists():
                    shutil.rmtree(save_dir)
                save_dir.mkdir(parents=True, exist_ok=True)

                data = utils.preprocess_data(
                    dependent_variable=dependent_variable, featuresets=featuresets
                )

                for seed in range(seeds):
                    print(
                        f"{bcolors.HEADER}{(current_model_name, dependent_variable, featuresets, seed)}{bcolors.ENDC}"
                    )
                    save_dir_seed = save_dir / str(seed)

                    optimizer_run = optimizer.Optimizer(
                        data=data,
                        save_dir=save_dir_seed,
                        dependent_variable=dependent_variable,
                        seed=seed,
                        experiment=experiment,
                        current_model_name=current_model_name,
                        n_trials=n_trials,
                    )
                    mcc = optimizer_run.run_optimization()
                    mccs_experiment.append(mcc)

                mean_mcc = statistics.mean(mccs_experiment)
                std_mcc = (
                    statistics.stdev(mccs_experiment) if len(mccs_experiment) > 1 else float("nan")
                )
                pd.DataFrame(
                    {
                        "seed": list(range(seeds)) + ["mean", "std"],
                        "mcc": mccs_experiment + [mean_mcc, std_mcc],
                    }
                ).to_csv(save_dir / "scores.csv", index=False)

                mccs_model.append(mean_mcc)

        mean_mcc_model = statistics.mean(mccs_model)
        if mean_mcc_model > best_mean_mcc_model:
            best_model_name = current_model_name
            best_mean_mcc_model = mean_mcc_model

    return best_model_name