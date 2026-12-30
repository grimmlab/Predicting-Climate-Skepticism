import datetime
import importlib
import inspect
import os
import pathlib

import numpy as np
import optuna
import pandas as pd
import shap
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder

DEFAULT_DATA_PATH = pathlib.Path(
    os.environ.get(
        "CLIMATE_DATA_PATH",
        "/Volumes/BITStorage/Workspace/Josef/Predicting-Climate-Skepticism/ClimateDeniers.csv",
    )
)

CONTINUOUS_COLS = {
    "Age",
    "Children",
    "Year of Migration to NUTS2-Region",
    "Unemployment Rate in NUTS2-Region",
    "Innovation Level NUTS2-Region",
    "Time Preferences (Patience)",
    "Risk Preferences",
    "Positive Reciprocity",
    "Negative Reciprocity",
    "Altruism",
    "Trust",
    "Care Score",
    "Fairness Score",
    "In-Group Score",
    "Authority Score",
    "Purity Score",
    "Subjective Well-Being",
}

EXPERIMENTS_DICT = {
    "DEMOGRAPHICS": [
        "Gender", "Age", "Income", "Education Level", "Marital Status", "Children",
        "Job", "Job Field", "Religion", "Religion Practice",
        "Born in Germany", "Country of Birth", "School Enrollment Germany",
        "Country of School Enrollment", "Year of Migration to NUTS2-Region",
        "Federal State", "NUTS2-Region", "Unemployment Rate in NUTS2-Region",
        "Innovation Level NUTS2-Region",
    ],
    "DISPOSITIONS": [
        "Time Preferences (Patience)", "Risk Preferences", "Positive Reciprocity",
        "Negative Reciprocity", "Altruism", "Trust",
        "Care Score", "Fairness Score", "In-Group Score", "Authority Score", "Purity Score",
    ],
    "CONVICTIONS": [
        "Subjective Well-Being", "Household COVID coping", "Salary Cuts COVID19",
        "Corporate Innovativeness NUTS2", "Political Orientation", "Voting Poll",
        "Trust City Council", "Trust Federal Government", "Trust National Government",
        "Trust UN", "Trust EU",
    ],
    "CLIMATE_OPINION": [
        "Knowledge EU Climate Politics", "Climate Joint Action", "EU Climate Protection",
        "Germany Climate Protection", "NUTS2 Climate Protection",
        "Climate Forecast Trustworthy", "Media Coverage Exaggerated",
        "Trust Climate Scientists", "Trust Climate Companies",
        "Climate Extreme Weather", "Climate Scientist Disagree", "Action Single Person",
        "Climate Children Schooling", "Importance EU Climate Goal",
        "Climate Impact Voting Decision",
    ],
    "CLIMATE_POLICY": [
        "Approval EU Economic Advantages", "Fossil Fuels Energy Security",
        "Enhancing Innovations / Competitiveness", "Mitigation Positive Effects",
        "Climate Social Inequality",
    ],
    "CLIMATE_SUPPORT": [
        "Funding Research", "Tax Rebates Energy Efficiency", "Import. Ambitious Goals",
        "Import. Energy Efficiency", "Phase-Out Coal", "Energy Transition Subsidies",
        "Minimizing Emissions", "Carbon Tax Approval", "Import. Emission Trading System",
    ],
    "CLIMATE_ACTIONS": [
        "Public Display Measure", "Donation Climate", "Volunteer Climate Action",
        "Discuss Politican", "Protest Action", "Contact News", "Social Media Sharing",
    ],
}

VALID_SUBGROUPS = {
    "east_germany", "west_germany", "young_age", "old_age",
    "low_income", "high_income", "male", "female",
    "non_academics", "academics",
}


def _ordinal_encode(df: pd.DataFrame, col: str, categories: list) -> None:
    raw_na = df[col].isna().sum()
    encoder = OrdinalEncoder(
        categories=[categories],
        handle_unknown="use_encoded_value",
        unknown_value=np.nan,
        encoded_missing_value=np.nan,
    )
    df[col] = encoder.fit_transform(df[[col]])
    new_na = df[col].isna().sum() - raw_na
    if new_na > 0:
        print(f"Warning: {new_na} unknown value(s) in '{col}' mapped to NaN.")


def _one_hot_encode(df: pd.DataFrame, cols: list, drop_first: bool = False) -> pd.DataFrame:
    df = df.copy()
    has_na = [c for c in cols if df[c].isna().any()]
    if has_na:
        # Create explicit _nan columns only when missingness actually occurs
        df = pd.get_dummies(df, columns=has_na, dtype=int, dummy_na=True, drop_first=False)
    no_na = [c for c in cols if c not in has_na]
    if no_na:
        df = pd.get_dummies(df, columns=no_na, dtype=int, dummy_na=False, drop_first=drop_first)
    return df


def encode_data(data: pd.DataFrame, featuresets: list, dependent_variable: str) -> pd.DataFrame:
    data = data.copy()

    # Drop missing targets BEFORE encoding so labels are never imputed
    n_before = len(data)
    data = data.dropna(subset=[dependent_variable]).copy()
    n_dropped = n_before - len(data)
    if n_dropped:
        print(f"Dropped {n_dropped} rows with missing target '{dependent_variable}'.")

    if dependent_variable == "Impact":
        _ordinal_encode(data, dependent_variable, ["Very low", "Rather low", "Rather high", "Very high"])
    else:
        _ordinal_encode(
            data,
            dependent_variable,
            ["Completely disagree", "Rather disagree", "Rather agree", "Completely agree"],
        )

    if data[dependent_variable].isna().any():
        bad = data[dependent_variable].isna().sum()
        raise ValueError(
            f"{bad} unexpected label(s) in target '{dependent_variable}' could not be ordinal-encoded."
        )
    data[dependent_variable] = data[dependent_variable].astype(int)

    if "DEMOGRAPHICS" in featuresets:

        _ordinal_encode(
            data,
            "Income",
            [
                "<= 200 EUR", "200 - 300 EUR", "300 - 400 EUR", "400 - 500 EUR",
                "500 - 625 EUR", "625 - 750 EUR", "750 - 875 EUR", "875 - 1000 EUR",
                "1000 - 1125 EUR", "1125 - 1250 EUR", "1250 - 1375 EUR", "1375 - 1500 EUR",
                "1500 - 1750 EUR", "1750 - 2000 EUR", "2000 - 2250 EUR", "2250 - 2500 EUR",
                "2500 - 2750 EUR", "2750 - 3000 EUR", "3000 - 4000 EUR", "4000 - 5000 EUR",
                "5000 - 7500 EUR", ">=7500 EUR",
            ],
        )

        # Keep "Other" out of the ordinal rank (below "No degree")
        data["Education Level Other"] = (data["Education Level"] == "Other").astype(int)
        edu_series = data["Education Level"].replace("Other", np.nan)
        data["Education Level"] = edu_series
        _ordinal_encode(
            data,
            "Education Level",
            [
                "No degree", "Secondary School", "Middle School",
                "High School Diploma", "Apprenticeship", "College", "Doctorate, Habilitation",
            ],
        )

        _ordinal_encode(
            data,
            "Religion Practice",
            [
                "Never", "Less frequently", "Several times a year",
                "One to three times a month", "Once a week", "More than once a week",
            ],
        )

        data["Children"] = pd.to_numeric(
            data["Children"].replace({"None": 0, "5 or more": 6}), errors="coerce"
        )

        # Avoid 0-vs-1990 artificial cliff: coerce non-years to NaN + add binary indicator
        # Verify guessed typo corrections ('197q'->1970, '19i8'->1998) against raw data
        mig_raw = data["Year of Migration to NUTS2-Region"].replace(
            {"197q": 1970, "19i8": 1998, "1ß65": 1965, "2oo6": 2006}
        )
        mig_year = pd.to_numeric(mig_raw, errors="coerce")
        mig_year = mig_year.where((mig_year >= 1900) & (mig_year <= 2026), np.nan)
        data["Migration Year Known"] = mig_year.notna().astype(int)
        data["Year of Migration to NUTS2-Region"] = mig_year

        # Drop ultra-sparse country columns and nested NUTS2-Region
        # (subgroup filtering already ran earlier in preprocess_data;
        # Unemployment Rate & Innovation Level stay as continuous NUTS2 proxies).
        data = data.drop(
            columns=["Country of Birth", "Country of School Enrollment", "NUTS2-Region"]
        )

        # Clean binary encoding (avoids dummy_na=True overriding drop_first=True);
        # NaNs remain NaN and are mode-imputed inside each CV fold by impute_data().
        for col in ["Born in Germany", "School Enrollment Germany"]:
            data[col] = data[col].map({"Yes": 1, "No": 0})

        data = _one_hot_encode(
            data,
            ["Job", "Marital Status", "Gender", "Job Field", "Religion", "Federal State"],
            drop_first=False,
        )

    if "CONVICTIONS" in featuresets:
        # Keep non-response separate instead of ordering it below "Completely disagree"
        corp = data["Corporate Innovativeness NUTS2"].replace("No information provided", np.nan)
        data["Corporate Innovativeness NUTS2 Missing"] = corp.isna().astype(int)
        data["Corporate Innovativeness NUTS2"] = corp
        _ordinal_encode(
            data,
            "Corporate Innovativeness NUTS2",
            [
                "Completely disagree", "Rather disagree", "Neither agree nor disagree", "Rather agree", "Completely agree",
            ],
        )

        data["Subjective Well-Being"] = pd.to_numeric(
            data["Subjective Well-Being"].replace(
                {"Completely satisfied": 10, "Not satisfied at all": 0}
            ),
            errors="coerce",
        )

        data = _one_hot_encode(data, ["Voting Poll"], drop_first=False)

    if "CLIMATE_POLICY" in featuresets:
        _ordinal_encode(
            data,
            "Climate Social Inequality",
            ["Strongly decrease", "Slightly decrease", "No change", "Slightly increase", "Strongly increase"],
        )
        for col in [
            "Approval EU Economic Advantages", "Fossil Fuels Energy Security",
            "Enhancing Innovations / Competitiveness", "Mitigation Positive Effects",
        ]:
            _ordinal_encode(
                data,
                col,
                ["Completely disagree", "Rather disagree", "Rather agree", "Completely agree"],
            )

    if "CLIMATE_SUPPORT" in featuresets:
        for col in [
            "Import. Ambitious Goals", "Import. Energy Efficiency", "Import. Emission Trading System",
        ]:
            _ordinal_encode(
                data,
                col,
                ["Not at all important", "Not very important", "Fairly important", "Very important"],
            )
        for col in [
            "Energy Transition Subsidies", "Minimizing Emissions",
            "Funding Research", "Phase-Out Coal", "Carbon Tax Approval",
            "Tax Rebates Energy Efficiency",
        ]:
            _ordinal_encode(
                data,
                col,
                ["Completely disagree", "Rather disagree", "Rather agree", "Completely agree"],
            )

    if "CLIMATE_OPINION" in featuresets:
        _ordinal_encode(
            data,
            "Knowledge EU Climate Politics",
            ["Not at all", "Very little", "Little", "Much", "Very much"],
        )
        _ordinal_encode(
            data,
            "Climate Impact Voting Decision",
            ["Very unimportant", "Unimportant", "Neither unimportant nor important", "Important", "Very important"],
        )
        for col in [
            "Importance EU Climate Goal", "Climate Joint Action", "Action Single Person",
            "Climate Forecast Trustworthy", "Climate Scientist Disagree",
            "Media Coverage Exaggerated", "Climate Children Schooling", "Climate Extreme Weather",
        ]:
            _ordinal_encode(
                data,
                col,
                ["Completely disagree", "Rather disagree", "Rather agree", "Completely agree"],
            )

    if "CLIMATE_ACTIONS" in featuresets:
        for col in [
            "Public Display Measure", "Donation Climate", "Volunteer Climate Action",
            "Discuss Politican", "Protest Action", "Contact News", "Social Media Sharing",
        ]:
            _ordinal_encode(
                data,
                col,
                [
                    "Definitely would not", "Probably would not", "Probably would",
                    "Definitely would", "Already doing this",
                ],
            )

    return data


def get_indexes(df: pd.DataFrame, n_splits: int = 5, target_column: str = None, seed: int = None):
    splitter = (
        StratifiedKFold(n_splits=n_splits, random_state=seed, shuffle=True)
        if target_column != "climate_eb_problem"
        else KFold(n_splits=n_splits, random_state=seed, shuffle=True)
    )
    X = df.drop(columns=[target_column])
    y = df[target_column]
    train_indexes, test_indexes = [], []
    for train_idx, test_idx in splitter.split(X, y):
        train_indexes.append(train_idx)
        test_indexes.append(test_idx)
    return train_indexes, test_indexes


def create_new_study(seed) -> optuna.study.Study:
    study_name = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        load_if_exists=False,
    )


def get_mapping_name_to_class() -> dict:
    models_dir = pathlib.Path(__file__).resolve().parent / "models"
    modules_mapped = {}
    for path in sorted(models_dir.glob("*.py")):
        if path.name == "__init__.py":
            continue
        file_name = path.stem
        module_name = f"models.{file_name}"
        module = importlib.import_module(module_name)
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ == module_name and not inspect.isabstract(cls):
                modules_mapped[file_name] = cls
    return modules_mapped


def preprocess_data(
    dependent_variable: str,
    featuresets: list,
    csv_path: pathlib.Path = DEFAULT_DATA_PATH,
) -> pd.DataFrame:
    unknown = set(featuresets) - set(EXPERIMENTS_DICT) - VALID_SUBGROUPS
    if unknown:
        raise ValueError(f"Unknown featureset/subgroup token(s): {sorted(unknown)}")

    featuresets_to_select = [s for s in featuresets if s in EXPERIMENTS_DICT]
    if not featuresets_to_select:
        raise ValueError(f"No valid featureset provided in {featuresets}.")

    subgroups_selected = [s for s in featuresets if s in VALID_SUBGROUPS]
    if subgroups_selected and "DEMOGRAPHICS" not in featuresets_to_select:
        raise ValueError(
            f"Subgroup filter(s) {subgroups_selected} require 'DEMOGRAPHICS' in featuresets."
        )

    usecols = [dependent_variable]
    for fs in featuresets_to_select:
        usecols.extend(EXPERIMENTS_DICT[fs])
    usecols = list(dict.fromkeys(usecols))

    full_data = pd.read_csv(csv_path, usecols=usecols, keep_default_na=False, na_values="", low_memory=False)

    if "east_germany" in subgroups_selected:
        full_data = full_data[full_data["Federal State"].isin([
            "Brandenburg", "Thuringia", "Saxony-Anhalt", "Saxony",
            "Mecklenburg-Western Pomerania", "Berlin",
        ])]
    if "west_germany" in subgroups_selected:
        full_data = full_data[full_data["Federal State"].isin([
            "Baden-Württemberg", "Bavaria", "Bremen", "Hamburg", "Hesse",
            "Lower Saxony", "North Rhine-Westphalia", "Rhineland-Palatinate",
            "Saarland", "Schleswig-Holstein",
        ])]
    if "young_age" in subgroups_selected:
        age = pd.to_numeric(full_data["Age"], errors="coerce")
        full_data = full_data[age < age.median()]
    if "old_age" in subgroups_selected:
        age = pd.to_numeric(full_data["Age"], errors="coerce")
        full_data = full_data[age >= age.median()]
    if "low_income" in subgroups_selected:
        full_data = full_data[full_data["Income"].isin([
            "<= 200 EUR", "200 - 300 EUR", "300 - 400 EUR", "400 - 500 EUR",
            "500 - 625 EUR", "625 - 750 EUR", "750 - 875 EUR", "875 - 1000 EUR",
            "1000 - 1125 EUR", "1125 - 1250 EUR", "1250 - 1375 EUR",
        ])]
    if "high_income" in subgroups_selected:
        full_data = full_data[full_data["Income"].isin([
            "1375 - 1500 EUR", "1500 - 1750 EUR", "1750 - 2000 EUR", "2000 - 2250 EUR",
            "2250 - 2500 EUR", "2500 - 2750 EUR", "2750 - 3000 EUR", "3000 - 4000 EUR",
            "4000 - 5000 EUR", "5000 - 7500 EUR", ">=7500 EUR",
        ])]
    if "male" in subgroups_selected:
        full_data = full_data[full_data["Gender"] == "Male"]
    if "female" in subgroups_selected:
        full_data = full_data[full_data["Gender"] == "Female"]
    if "non_academics" in subgroups_selected:
        full_data = full_data[full_data["Education Level"].isin([
            "No degree", "Secondary School", "Middle School", "High School Diploma", "Apprenticeship",
        ])]
    if "academics" in subgroups_selected:
        full_data = full_data[full_data["Education Level"].isin([
            "College", "Doctorate, Habilitation",
        ])]

    full_data = encode_data(full_data, featuresets, dependent_variable)
    full_data.columns = full_data.columns.str.replace("_", " ", regex=False)

    if len(full_data) == 0:
        raise ValueError(f"Zero rows left after preprocessing {dependent_variable} / {featuresets}.")

    dataset_dir = pathlib.Path("datasets/preprocessed")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    full_data.to_csv(
        dataset_dir / f"{dependent_variable}_{'_'.join(featuresets)}.csv",
        index=False,
    )
    return full_data


def impute_data(train: pd.DataFrame, test: pd.DataFrame, dependent_variable: str = None):
    # Exclude target column from imputation when known
    if dependent_variable is not None and dependent_variable in train.columns:
        feat_cols = [c for c in train.columns if c != dependent_variable]
    else:
        feat_cols = list(train.columns)

    cont_cols = [c for c in feat_cols if c in CONTINUOUS_COLS]
    disc_cols = [c for c in feat_cols if c not in CONTINUOUS_COLS]

    train_imp = train.astype({c: float for c in feat_cols})
    test_imp = test.astype({c: float for c in feat_cols})

    if cont_cols:
        imp_cont = SimpleImputer(strategy="median", keep_empty_features=True).fit(train[cont_cols])
        train_imp[cont_cols] = imp_cont.transform(train[cont_cols])
        test_imp[cont_cols] = imp_cont.transform(test[cont_cols])

    if disc_cols:
        imp_disc = SimpleImputer(strategy="most_frequent", keep_empty_features=True).fit(train[disc_cols])
        train_imp[disc_cols] = imp_disc.transform(train[disc_cols])
        test_imp[disc_cols] = imp_disc.transform(test[disc_cols])

    return train_imp, test_imp


def compute_shap(
    final_model,
    train_val,
    test,
    dependent_variable,
    max_background: int = 200,
    seed: int = 42,
):
    X_train_val = train_val.drop(dependent_variable, axis=1)
    X_test = test.drop(dependent_variable, axis=1)

    est = final_model.model
    if isinstance(est, xgb.XGBClassifier):
        # Exact tree-path SHAP on per-class log-odds (fast, zero background subsampling).
        explainer = shap.TreeExplainer(est)
        return explainer(X_test)

    background = (
        X_train_val.sample(n=max_background, random_state=seed)
        if len(X_train_val) > max_background
        else X_train_val
    )
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.Explainer(final_model.predict_proba, masker, seed=seed)
    return explainer(X_test)