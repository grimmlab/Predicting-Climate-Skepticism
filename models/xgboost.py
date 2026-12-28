import xgboost as xgb
from models import base_model_


class XGBoost(base_model_.BaseModel):

    def define_model(self) -> xgb.XGBClassifier:
        self.sampling = self.suggest_hyperparam_to_optuna('sampling')
        if self.sampling is not None:
            self.sampling_strategy = self.suggest_hyperparam_to_optuna('sampling_strategy')
            if self.sampling == "over" and self.sampling_strategy == "minmajority":
                self.sampling_strategy = "minority"
            elif self.sampling == "under" and self.sampling_strategy == "minmajority":
                self.sampling_strategy = "majority"

        return xgb.XGBClassifier(
            random_state=self.seed,
            verbosity=0,
            tree_method="hist",
            device="cpu",
            n_jobs=-1,
            max_depth=self.suggest_hyperparam_to_optuna('max_depth'),
            min_child_weight=self.suggest_hyperparam_to_optuna('min_child_weight'),
            n_estimators=self.suggest_hyperparam_to_optuna('n_estimators'),
            learning_rate=self.suggest_hyperparam_to_optuna('learning_rate'),
            subsample=self.suggest_hyperparam_to_optuna('subsample'),
            colsample_bytree=self.suggest_hyperparam_to_optuna('colsample_bytree'),
            gamma=self.suggest_hyperparam_to_optuna('gamma'),
            reg_lambda=self.suggest_hyperparam_to_optuna('reg_lambda'),
            reg_alpha=self.suggest_hyperparam_to_optuna('reg_alpha'),
        )

    def define_hyperparams_to_tune(self) -> dict:
        return {
            'max_depth': {
                'datatype': 'int',
                'lower_bound': 1,
                'upper_bound': 10,
            },
            'min_child_weight': {
                'datatype': 'float',
                'lower_bound': 1.0,
                'upper_bound': 50.0,
                'log': True,
            },
            'n_estimators': {
                'datatype': 'int',
                'lower_bound': 50,
                'upper_bound': 1000,
                'step': 50,
            },
            'learning_rate': {
                'datatype': 'float',
                'lower_bound': 0.01,
                'upper_bound': 0.3,
                'log': True,
            },
            'subsample': {
                'datatype': 'float',
                'lower_bound': 0.5,
                'upper_bound': 1.0,
                'step': 0.05,
            },
            'colsample_bytree': {
                'datatype': 'float',
                'lower_bound': 0.3,
                'upper_bound': 1.0,
                'step': 0.05,
            },
            'gamma': {
                'datatype': 'float',
                'lower_bound': 1e-4,
                'upper_bound': 5.0,
                'log': True,
            },
            'reg_lambda': {
                'datatype': 'float',
                'lower_bound': 1e-2,
                'upper_bound': 50.0,
                'log': True,
            },
            'reg_alpha': {
                'datatype': 'float',
                'lower_bound': 1e-4,
                'upper_bound': 10.0,
                'log': True,
            },
        }