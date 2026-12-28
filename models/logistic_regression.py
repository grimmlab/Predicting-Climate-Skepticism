import sklearn
from models import base_model_
import abc
import optuna

class LogisticRegression(base_model_.BaseModel, abc.ABC):

    def __init__(self, optuna_trial: optuna.trial.Trial, dependent_variable: str):
        super().__init__(optuna_trial=optuna_trial, dependent_variable=dependent_variable)

    def define_model(self) -> sklearn.linear_model.LogisticRegression:

        self.sampling = self.suggest_hyperparam_to_optuna('sampling')
        if self.sampling != None:
            self.sampling_strategy = self.suggest_hyperparam_to_optuna('sampling_strategy')
            if self.sampling == "over" and self.sampling_strategy == "minmajority":
                self.sampling_strategy = "minority"
            if self.sampling == "under" and self.sampling_strategy == "minmajority":
                self.sampling_strategy = "majority"

        self.x_scaler = sklearn.preprocessing.StandardScaler()

        alpha = self.suggest_hyperparam_to_optuna('alpha')
        l1_ratio = self.suggest_hyperparam_to_optuna('l1_ratio')
        params = {}
        params.update({'random_state': 42})
        params.update({'fit_intercept': True})
        params.update({'max_iter': 10000})
        params.update({'tol': 1e-4})
        params.update({'warm_start': False})
        return sklearn.linear_model.LogisticRegression(alpha=alpha, l1_ratio=l1_ratio, **params)

    def define_hyperparams_to_tune(self) -> dict:
        """
        See :obj:`~ForeTiS.model._base_model.BaseModel` for more information on the format.
        """
        return {
            'alpha': {
                'datatype': 'float',
                'lower_bound': 10**-3,
                'upper_bound': 10**3,
                'log': True
            },
            'l1_ratio': {
                'datatype': 'categorical',
                'list_of_values': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            }
        }
