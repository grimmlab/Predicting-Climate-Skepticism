import pandas as pd
import numpy as np
import optuna
import pathlib
import shutil
import copy

import utils
from models import base_model_
import warnings
warnings.filterwarnings('ignore')
import sklearn
import joblib
import traceback
import imblearn

optuna.logging.set_verbosity(optuna.logging.WARNING)

class Optimizer:

    def __init__(
            self, data: pd.DataFrame = None, save_dir: pathlib.Path = None, dependent_variable: str = None,
            seed: int = None, experiment: str = None, current_model_name: str = None) -> None:
        self.data = data
        self.save_dir = save_dir
        self.dependent_variable = dependent_variable
        self.experiment = experiment
        self.folds = 5
        self.seed = seed
        self.current_model_name = current_model_name

    def objective(self, trial: optuna.trial.Trial, train_val):

        unfitted_model: base_model_.BaseModel = utils.get_mapping_name_to_class()[self.current_model_name](
            optuna_trial=trial, dependent_variable=self.dependent_variable)

        self.save_dir.joinpath('temp').mkdir(parents=True, exist_ok=True)
        unfitted_model.save_model(path=self.save_dir.joinpath('temp'), filename=f'unfitted_model_trial {trial.number}')

        objective_values = []

        train_indexes, val_indexes = utils.get_indexes(df=train_val, target_column=self.dependent_variable, n_splits=self.folds)

        for fold in range(self.folds):
            model = copy.deepcopy(unfitted_model)

            train, val = (
                train_val.iloc[train_indexes[fold]],
                train_val.iloc[val_indexes[fold]],
            )

            train, val = utils.impute_data(train, val)

            if hasattr(model, 'sampling') and hasattr(model, 'sampling_strategy'):
                if model.sampling == "over":
                    sampler = imblearn.over_sampling.RandomOverSampler(
                        sampling_strategy=model.sampling_strategy, random_state=self.seed)
                else:
                    sampler = imblearn.under_sampling.RandomUnderSampler(
                        sampling_strategy=model.sampling_strategy, random_state=self.seed)
                train_X_sampled, train_y_sampled = sampler.fit_resample(
                    train.drop(self.dependent_variable, axis=1), train[self.dependent_variable]
                )
                train = pd.concat([train_X_sampled, train_y_sampled], axis=1)
                train = train.sample(frac=1).reset_index(drop=True)

            try:
                y_pred = model.train_val_loop(train=train, val=val)
            except ValueError as exc:
                print(traceback.format_exc())
                print(exc)
                print(trial.params)
                print('Trial failed. Error in model creation.')
                utils.clean_up_after_exception(trial_number=trial.number, save_dir=self.save_dir)
                raise optuna.exceptions.TrialPruned()

            objective_value = sklearn.metrics.matthews_corrcoef(val[self.dependent_variable], y_pred)

            objective_values.append(objective_value)

        current_val_result = float(np.mean(objective_values))

        return current_val_result

    def run_optimization(self):

        train_val, test = sklearn.model_selection.train_test_split(
            self.data, test_size=0.2, random_state=self.seed, stratify=self.data[self.dependent_variable])

        study = utils.create_new_study(seed=self.seed)
        study.optimize(lambda trial: self.objective(trial=trial, train_val=train_val), n_trials=1, show_progress_bar=True)

        final_model = joblib.load(self.save_dir.joinpath('temp', f'unfitted_model_trial {study.best_trial.number}'))

        shutil.rmtree(self.save_dir.joinpath('temp'))

        train_val, test = utils.impute_data(train_val, test)

        sampling = study.best_params["sampling"]
        if sampling != None:
            sampling_strategy = study.best_params["sampling_strategy"]
            if sampling == "over" and sampling_strategy == "minmajority":
                sampling_strategy = "minority"
            if sampling == "under" and sampling_strategy == "minmajority":
                sampling_strategy = "majority"

            if sampling == "over":
                sampler = imblearn.over_sampling.RandomOverSampler(sampling_strategy=sampling_strategy,
                                                                   random_state=self.seed)
            else:
                sampler = imblearn.under_sampling.RandomUnderSampler(sampling_strategy=sampling_strategy,
                                                                     random_state=self.seed)
            train_val_X_sampled, train_val_y_sampled = sampler.fit_resample(
                train_val.drop(self.dependent_variable, axis=1), train_val[self.dependent_variable]
            )
            train_val = pd.concat([train_val_X_sampled, train_val_y_sampled], axis=1)
            train_val = train_val.sample(frac=1).reset_index(drop=True)

        train_val.to_csv(self.save_dir.joinpath("train_val.csv"), index=False)
        test.to_csv(self.save_dir.joinpath("test.csv"), index=False)

        final_model.retrain(train_val)

        final_model.save_model(path=self.save_dir, filename='model')

        predictions = final_model.predict(test)

        return sklearn.metrics.matthews_corrcoef(y_true=test[self.dependent_variable], y_pred=predictions)
