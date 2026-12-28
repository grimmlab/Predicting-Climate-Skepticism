from sklearn.linear_model import LogisticRegression as SkLogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from models import base_model_


class LogisticRegression(base_model_.BaseModel):
    def define_model(self) -> Pipeline:
        self.sampling = self.suggest_hyperparam_to_optuna('sampling')
        if self.sampling is not None:
            self.sampling_strategy = self.suggest_hyperparam_to_optuna('sampling_strategy')
            if self.sampling == "over" and self.sampling_strategy == "minmajority":
                self.sampling_strategy = "minority"
            elif self.sampling == "under" and self.sampling_strategy == "minmajority":
                self.sampling_strategy = "majority"

        alpha = self.suggest_hyperparam_to_optuna('alpha')
        l1_ratio = self.suggest_hyperparam_to_optuna('l1_ratio')

        return Pipeline([
            ('scaler', StandardScaler()),
            ('clf', SkLogisticRegression(
                alpha=alpha,
                l1_ratio=l1_ratio,
                solver='saga',
                fit_intercept=True,
                max_iter=10000,
                tol=1e-4,
                random_state=self.seed,
            )),
        ])

    def define_hyperparams_to_tune(self) -> dict:
        return {
            'alpha': {
                'datatype': 'float',
                'lower_bound': 10**-3,
                'upper_bound': 10**3,
                'log': True,
            },
            'l1_ratio': {
                'datatype': 'float',
                'lower_bound': 0.0,
                'upper_bound': 1.0,
                'step': 0.1,
            },
        }