import inspect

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

        sig = inspect.signature(SkLogisticRegression.__init__).parameters
        reg_kwargs = {'l1_ratio': l1_ratio}
        if 'alpha' in sig:
            reg_kwargs['alpha'] = alpha
        else:
            reg_kwargs['C'] = 1.0 / alpha
            if sig['l1_ratio'].default is None:
                reg_kwargs['penalty'] = 'elasticnet'

        return Pipeline([
            ('scaler', StandardScaler()),
            ('clf', SkLogisticRegression(
                solver='saga',
                fit_intercept=True,
                max_iter=10000,
                tol=1e-4,
                random_state=self.seed,
                **reg_kwargs,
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