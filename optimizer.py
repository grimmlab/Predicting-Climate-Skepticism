import copy
import pathlib
import shutil
import traceback

import joblib
import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import train_test_split

import utils
from models import base_model_

optuna.logging.set_verbosity(optuna.logging.WARNING)


class Optimizer:

    def __init__(
        self,
        data: pd.DataFrame = None,
        save_dir: pathlib.Path = None,
        dependent_variable: str = None,
        seed: int = None,
        experiment: str = None,
        current_model_name: str = None,
        n_trials: int = 50,
    ) -> None:
        self.data = data
        self.save_dir = save_dir
        self.dependent_variable = dependent_variable
        self.experiment = experiment
        self.folds = 5
        self.seed = seed
        self.current_model_name = current_model_name
        self.n_trials = n_trials

    def _resample(
        self,
        df: pd.DataFrame,
        sampling: str,
        sampling_strategy: str,
        random_state: int,
    ) -> pd.DataFrame:
        if sampling_strategy == "minmajority":
            sampling_strategy = "minority" if sampling == "over" else "majority"

        if sampling == "over":
            sampler = RandomOverSampler(
                sampling_strategy=sampling_strategy, random_state=random_state
            )
        elif sampling == "under":
            sampler = RandomUnderSampler(
                sampling_strategy=sampling_strategy, random_state=random_state
            )
        else:
            raise ValueError(f"Unsupported sampling method: {sampling!r}")

        X_sampled, y_sampled = sampler.fit_resample(
            df.drop(self.dependent_variable, axis=1),
            df[self.dependent_variable],
        )
        resampled = pd.concat([X_sampled, y_sampled], axis=1)
        return resampled.sample(frac=1, random_state=random_state).reset_index(drop=True)

    def objective(self, trial: optuna.trial.Trial, folds_data: list, temp_dir: pathlib.Path):
        temp_path = temp_dir / f"unfitted_model_trial_{trial.number}.joblib"

        try:
            unfitted_model: base_model_.BaseModel = utils.get_mapping_name_to_class()[
                self.current_model_name
            ](optuna_trial=trial, dependent_variable=self.dependent_variable, seed=self.seed)

            unfitted_model.save_model(path=temp_dir, filename=temp_path.name)

            sampling = getattr(unfitted_model, "sampling", None)
            sampling_strategy = getattr(unfitted_model, "sampling_strategy", None)

            objective_values = []
            for fold, (train_imp, val_imp) in enumerate(folds_data):
                model = copy.deepcopy(unfitted_model)
                if sampling is not None:
                    fold_seed = self.seed + fold if self.seed is not None else None
                    train_fold = self._resample(
                        train_imp, sampling, sampling_strategy, random_state=fold_seed
                    )
                else:
                    train_fold = train_imp

                y_pred = model.train_val_loop(train=train_fold, val=val_imp)
                objective_values.append(
                    matthews_corrcoef(val_imp[self.dependent_variable], y_pred)
                )

            return float(np.mean(objective_values))

        except ValueError as exc:
            print(traceback.format_exc())
            print(exc)
            print(trial.params)
            print("Trial failed. Pruning trial.")
            temp_path.unlink(missing_ok=True)
            raise optuna.exceptions.TrialPruned()

    def run_optimization(self):
        self.save_dir.mkdir(parents=True, exist_ok=True)
        temp_dir = self.save_dir / "temp"
        temp_dir.mkdir(parents=True, exist_ok=True)

        train_val, test = train_test_split(
            self.data,
            test_size=0.2,
            random_state=self.seed,
            stratify=self.data[self.dependent_variable],
        )

        train_indexes, val_indexes = utils.get_indexes(
            df=train_val,
            target_column=self.dependent_variable,
            n_splits=self.folds,
            seed=self.seed,
        )
        folds_data = [
            utils.impute_data(
                train_val.iloc[train_indexes[fold]].copy(),
                train_val.iloc[val_indexes[fold]].copy(),
                dependent_variable=self.dependent_variable,
            )
            for fold in range(self.folds)
        ]

        try:
            study = utils.create_new_study(seed=self.seed)
            study.optimize(
                lambda trial: self.objective(
                    trial=trial, folds_data=folds_data, temp_dir=temp_dir
                ),
                n_trials=self.n_trials,
                show_progress_bar=True,
            )

            completed = study.get_trials(states=[optuna.trial.TrialState.COMPLETE])
            if not completed:
                raise RuntimeError(
                    f"All {self.n_trials} Optuna trials failed/pruned for "
                    f"{self.current_model_name} / {self.dependent_variable} / {self.experiment}."
                )

            final_model = joblib.load(
                temp_dir / f"unfitted_model_trial_{study.best_trial.number}.joblib"
            )
        finally:
            if temp_dir.exists():
                shutil.rmtree(temp_dir)

        train_val, test = utils.impute_data(train_val, test, dependent_variable=self.dependent_variable)
        train_val.to_csv(self.save_dir / "train_val.csv", index=False)
        test.to_csv(self.save_dir / "test.csv", index=False)

        sampling = getattr(final_model, "sampling", None)
        sampling_strategy = getattr(final_model, "sampling_strategy", None)
        if sampling is not None:
            train_val_fit = self._resample(
                train_val, sampling, sampling_strategy, random_state=self.seed
            )
        else:
            train_val_fit = train_val

        final_model.retrain(train_val_fit)
        final_model.save_model(path=self.save_dir, filename="model")

        predictions = final_model.predict(test)
        return matthews_corrcoef(y_true=test[self.dependent_variable], y_pred=predictions)