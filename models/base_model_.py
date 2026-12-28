import abc
import pathlib

import joblib
import numpy as np
import optuna
import pandas as pd


class BaseModel(abc.ABC):

    def __init__(
        self,
        optuna_trial: optuna.trial.Trial,
        dependent_variable: str,
        seed: int = 42,
    ):
        self.optuna_trial = optuna_trial
        self.dependent_variable = dependent_variable
        self.seed = seed
        self.sampling = None
        self.sampling_strategy = None
        self.all_hyperparams = self.common_hyperparams()
        self.all_hyperparams.update(self.define_hyperparams_to_tune())
        self.model = self.define_model()
        # Clear live Optuna Trial so deepcopy/joblib don't copy or pickle it
        self.optuna_trial = None

    @abc.abstractmethod
    def define_hyperparams_to_tune(self) -> dict:
        """Define the hyperparameters to tune."""

    @abc.abstractmethod
    def define_model(self):
        """Define the model."""

    def _drop_target(self, X_in):
        if isinstance(X_in, pd.DataFrame) and self.dependent_variable in X_in.columns:
            return X_in.drop(self.dependent_variable, axis=1)
        return X_in

    def retrain(self, retrain: pd.DataFrame):
        x_train = retrain.drop(self.dependent_variable, axis=1)
        y_train = retrain[self.dependent_variable]
        self.model.fit(x_train, y_train)

    def predict(self, X_in) -> np.ndarray:
        return self.model.predict(self._drop_target(X_in))

    def predict_proba(self, X_in) -> np.ndarray:
        return self.model.predict_proba(self._drop_target(X_in))

    def train_val_loop(self, train: pd.DataFrame, val: pd.DataFrame) -> np.ndarray:
        self.retrain(train)
        return self.predict(X_in=val)

    def suggest_hyperparam_to_optuna(self, hyperparam_name: str):
        if self.optuna_trial is None:
            raise RuntimeError(
                "suggest_hyperparam_to_optuna() can only be called during initialization "
                "while self.optuna_trial is active."
            )
        if hyperparam_name not in self.all_hyperparams:
            raise KeyError(f"{hyperparam_name!r} not found in all_hyperparams dictionary.")
        spec = self.all_hyperparams[hyperparam_name]

        if hyperparam_name in self.optuna_trial.params:
            counter = 1
            while True:
                current_name = f"{hyperparam_name}_{counter}"
                if current_name not in self.optuna_trial.params:
                    optuna_param_name = current_name
                    break
                counter += 1
        else:
            optuna_param_name = hyperparam_name

        if spec["datatype"] == "categorical":
            if "list_of_values" not in spec:
                raise KeyError(
                    f"'list_of_values' for {hyperparam_name!r} not in all_hyperparams. "
                    "Check define_hyperparams_to_tune() of the model."
                )
            return self.optuna_trial.suggest_categorical(
                name=optuna_param_name, choices=spec["list_of_values"]
            )

        if spec["datatype"] in ("float", "int"):
            if "lower_bound" not in spec or "upper_bound" not in spec:
                raise KeyError(
                    f"'lower_bound' or 'upper_bound' for {hyperparam_name!r} not in all_hyperparams. "
                    "Check define_hyperparams_to_tune() of the model."
                )
            log = spec.get("log", False)
            step = spec.get("step")

            if spec["datatype"] == "int":
                step = 1 if step is None else step
                if log and step != 1:
                    raise ValueError(
                        f"Integer hyperparameter {hyperparam_name!r} cannot use log=True with step={step}."
                    )
                return self.optuna_trial.suggest_int(
                    name=optuna_param_name,
                    low=spec["lower_bound"],
                    high=spec["upper_bound"],
                    step=step,
                    log=log,
                )

            if log and step is not None:
                raise ValueError(
                    f"Float hyperparameter {hyperparam_name!r} cannot use log=True with step={step}."
                )
            return self.optuna_trial.suggest_float(
                name=optuna_param_name,
                low=spec["lower_bound"],
                high=spec["upper_bound"],
                step=step,
                log=log,
            )

        raise ValueError(
            f"{spec['datatype']!r} is not a valid datatype. "
            "Check define_hyperparams_to_tune() of the model."
        )

    def save_model(self, path: pathlib.Path, filename: str):
        joblib.dump(self, pathlib.Path(path).joinpath(filename), compress=3)

    @staticmethod
    def common_hyperparams():
        return {
            "sampling": {
                "datatype": "categorical",
                "list_of_values": [None, "over", "under"],
            },
            "sampling_strategy": {
                "datatype": "categorical",
                "list_of_values": ["all", "minmajority"],
            },
        }