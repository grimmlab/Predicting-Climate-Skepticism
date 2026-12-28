import optimizer
import utils
import pathlib
import os
import shutil
import statistics

class bcolors:
    HEADER = '\033[95m'
    ENDC = '\033[0m'

def run(DEPENDENT_VARIABLES: list, EXPERIMENTS: list, seeds: int):

    models_to_optimize = ["logistic_regression"] # , "xgboost"

    best_mean_mcc_model = 0

    for current_model_name in models_to_optimize:

        mccs_model = []

        if os.path.isdir(f"results/{current_model_name}"):
            shutil.rmtree(f"results/{current_model_name}")

        for dependent_variable in DEPENDENT_VARIABLES:

            for experiment in EXPERIMENTS:

                mccs_experiment = []

                featuresets = experiment.split("#")

                save_dir = pathlib.Path(f"results/{current_model_name}/{dependent_variable}/{experiment}/")
                save_dir.mkdir(parents=True, exist_ok=True)

                data = utils.preprocess_data(dependent_variable=dependent_variable, featuresets=featuresets)

                for seed in range(seeds):

                    print(f'{bcolors.HEADER}{current_model_name, dependent_variable, featuresets, seed}{bcolors.ENDC}')

                    save_dir_seed = save_dir.joinpath(str(seed))

                    optimizer_run = optimizer.Optimizer(
                        data=data, save_dir=save_dir_seed, dependent_variable=dependent_variable, seed=seed,
                        experiment=experiment, current_model_name=current_model_name)
                    mcc = optimizer_run.run_optimization()
                    mccs_experiment.append(mcc)

                with open(save_dir.joinpath('score.txt'), 'w') as f:
                    f.write(str(statistics.mean(mccs_experiment)))
                with open(save_dir.joinpath('score.txt'), 'w') as f:
                    f.write(str(statistics.stdev(mccs_experiment)))
                mccs_model.append(statistics.mean(mccs_experiment))

        mean_mcc_model = statistics.mean(mccs_model)
        if mean_mcc_model > best_mean_mcc_model:
            best_model_name = current_model_name
            best_mean_mcc_model = mean_mcc_model

    return best_model_name

