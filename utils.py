import pathlib
import numpy as np
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
import sklearn
import datetime
import optuna
import pandas as pd
import os
import inspect
import importlib
import joblib
import shap

def encode_data(data, featuresets, dependent_variable):

    if dependent_variable == "Impact":
        encoder = OrdinalEncoder(categories=[["Very low", "Rather low", "Rather high", "Very high"]])
        data[dependent_variable] = encoder.fit_transform(data[[dependent_variable]])
    else:
        encoder = OrdinalEncoder(
            categories=[['Completely disagree', 'Rather disagree', 'Rather agree', 'Completely agree']])
        data[dependent_variable] = encoder.fit_transform(data[[dependent_variable]])

    if "DEMOGRAPHICS" in featuresets:

        data[["Religion Practice"]] = data[["Religion Practice"]].fillna("Never")
        data[["Year of Migration to NUTS2-Region"]] = data[["Year of Migration to NUTS2-Region"]].fillna(0000)

        ## Ordinal enconding
        encoder = OrdinalEncoder(categories=[
            ['<= 200 EUR', '200 - 300 EUR', '300 - 400 EUR', '400 - 500 EUR', '500 - 625 EUR', '625 - 750 EUR',
             '750 - 875 EUR', '875 - 1000 EUR', '1000 - 1125 EUR', '1125 - 1250 EUR', '1250 - 1375 EUR', '1375 - 1500 EUR',
             '1500 - 1750 EUR', '1750 - 2000 EUR', '2000 - 2250 EUR', '2250 - 2500 EUR', '2500 - 2750 EUR',
             '2750 - 3000 EUR', '3000 - 4000 EUR', '4000 - 5000 EUR', '5000 - 7500 EUR', '>=7500 EUR']])
        data["Income"] = encoder.fit_transform(data[["Income"]])
        encoder = OrdinalEncoder(categories=[
            ["Other", "No degree", "Secondary School", "Middle School", "High School Diploma", "Apprenticeship",
             "Hochschule", "Doctorate, Habilitation"]], handle_unknown="use_encoded_value", unknown_value=np.nan)
        data["Education Level"] = encoder.fit_transform(data[["Education Level"]])
        encoder = OrdinalEncoder(categories=[[
            "Never", "Less frequently", "Several times a year", "One too three times a month", "Once a week",
            "More than once a week"]])
        data["Religion Practice"] = encoder.fit_transform(data[["Religion Practice"]])

        ## Replacement of certain values
        data["Children"] = data["Children"].replace(["None", "5 or more"], [0, 6]).astype(float)
        data['Year of Migration to NUTS2-Region'] = (data['Year of Migration to NUTS2-Region'].replace(
            ['Neud', 'Weiß', 'KEIN', 'weiß', 'Gieß', '40Ja', 'Y200', 'Deut', 'nein', 'Acht', 'Gar ', '197q', 'kein',
             'fünf', 'xxxx', '75 J', '10 j', "Germ", "oooo", '000/', "19i8", "Draw", '1ß65', "Oooo", '2oo6'],
            [0000, 0000, 0000, 0000, 0000, 0000, 0000, 0000, 0000, 0000, 0000, 1970, 0000, 0000, 0000, 0000, 0000, 0000,
             0000, 0000, 1998, 0000, 1965, 0000, 2006])).astype(float)

        ## one hot encoding
        data = (pd.get_dummies(data,
                               columns=["Job", "Marital Status", "Gender", "Job Field", "Religion", "Country of Birth",
                                        "Country of School Enrollment", "Federal State", "NUTS2-Region"], dtype="int"))
        data = (pd.get_dummies(data,
                               columns=["Born in Germany", "School Enrollment Germany"], dtype="int", drop_first=True))

    if "CONVICTIONS" in featuresets:

        if "PERSONAL_CONVICTION" in featuresets:
            data[["Corporate Innovativeness NUTS2"]] = data[["Corporate Innovativeness NUTS2"]].fillna("No information provided")

        ## Ordinal enconding
        encoder = OrdinalEncoder(
            categories=[['No information provided', 'Completely disagree', 'Rather disagree', 'Moderately disagree',
                         'Neither agree nor disagree', 'Slightly agree', 'Rather agree', 'Completely agree', np.nan]],
            encoded_missing_value=np.nan)
        data["Corporate Innovativeness NUTS2"] = encoder.fit_transform(data[["Corporate Innovativeness NUTS2"]])

        ## Replacement of certain values
        data["Subjective Well-Being"] = (
            data["Subjective Well-Being"].replace(["Completely satisfied", "Not satisfied at all"], [1, 10])).astype(float)

        ## one hot encoding
        data = pd.get_dummies(data, columns=["Voting Poll"], dtype="int")

    if "CLIMATE_POLICY" in featuresets:

        ## Ordinal encoding
        encoder = OrdinalEncoder(categories=[
            ["Strongly decrease", "Slightly decrease", "No change", "Slightly increase", "Strongly increase"]])
        data["Climate Social Inequality"] = encoder.fit_transform(data[["Climate Social Inequality"]])
        ordinal_cols_eb = \
            ["Approval EU Economic Advantages", "Fossil Fuels Energy Security",
             "Enhancing Innovations / Competitiveness", "Mitigation Positive Effects"]
        for col in ordinal_cols_eb:
            encoder = OrdinalEncoder(categories=[
                ['Completely disagree', 'Rather disagree', 'Rather agree', 'Completely agree']])
            data[col] = encoder.fit_transform(data[[col]])

    if "CLIMATE_SUPPORT" in featuresets:

        ## Ordinal encoding
        ordinal_cols_climate_eb = ["Import. Ambitious Goals", "Import. Energy Efficiency",
                                   "Import. Emission Trading System"]
        for col in ordinal_cols_climate_eb:
            encoder = OrdinalEncoder(categories=[
                ["Not at all important", "Not very important", "Fairly important", "Very important"]])
            data[col] = encoder.fit_transform(data[[col]])
        ordinal_cols_eb = ["Energy Transition Subsidies", "Minimizing Emissions"]
        for col in ordinal_cols_eb:
            encoder = OrdinalEncoder(categories=[
                ['Completely disagree', 'Rather disagree', 'Rather agree', 'Completely agree']])
            data[col] = encoder.fit_transform(data[[col]])
        ordinal_cols_policies = \
            ["Funding Research", "Phase-Out Coal", "Carbon Tax Approval", "Tax Rabates Energy Efficiency"]
        for col in ordinal_cols_policies:
            encoder = OrdinalEncoder(categories=[
                ['Completely disagree', 'Rather disagree', 'Rather agree', 'Completely agree']])
            data[col] = encoder.fit_transform(data[[col]])

    if "CLIMATE_OPINION" in featuresets:

        ## Ordinal encoding
        encoder = OrdinalEncoder(categories=[['Not at all', 'Very little', 'Little', 'Much', 'Very much']])
        data["Knowledge EU Climate Politics"] = encoder.fit_transform(data[["Knowledge EU Climate Politics"]])
        encoder = OrdinalEncoder(categories=[[
            "Very unimportant", "Unimportant", "Neither unimportant nor important", "Important", "Very important"]])
        data["Climate Impact Voting Decision"] = encoder.fit_transform(data[["Climate Impact Voting Decision"]])
        ordinal_cols_climate_state = [
            "Importance EU Climate Goal", "Climate Joint Action", "Action Single Person",
            "Climate Forecast Trustworthy", "Climate Scientist Disagree", "Media Coverage Exaggerated",
            "Climate Children Schooling", "Climate Extreme Weather"]
        for col in ordinal_cols_climate_state:
            encoder = OrdinalEncoder(categories=[
                ['Completely disagree', 'Rather disagree', 'Rather agree', 'Completely agree']])
            data[col] = encoder.fit_transform(data[[col]])

    if "CLIMATE_ACTIONS" in featuresets:

        ## Ordinal Encoding
        ordinal_cols_climate_actions = \
            ["Public Display Measure", "Donation Climate", "Volunteer Climate Action", "Discuss Politican",
             "Protest Action", "Contact News", "Social Media Sharing"]
        for col in ordinal_cols_climate_actions:
            encoder = OrdinalEncoder(categories=[
                ['Definitely would not', 'Probably would not', 'Probably would', 'Definitely would',
                 'Already doing this']])
            data[col] = encoder.fit_transform(data[[col]])

    return data


def get_indexes(df: pd.DataFrame, n_splits: int=5, target_column: str=None, seed: int=None):
    train_indexes = []
    test_indexes = []
    splitter = (
        sklearn.model_selection.StratifiedKFold(
            n_splits=n_splits, random_state=seed, shuffle=True)) if target_column != "climate_eb_problem" else (
        sklearn.model_selection.KFold(n_splits=n_splits, random_state=seed, shuffle=True))
    X = df.drop(columns=[target_column])
    y = df[target_column]
    for train_index, test_index in splitter.split(X, y):
        train_indexes.append(train_index)
        test_indexes.append(test_index)

    return train_indexes, test_indexes


def create_new_study(seed) -> optuna.study.Study:
    study_name = (datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    study = optuna.create_study(
        study_name=study_name, direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.PercentilePruner(percentile=80, n_min_trials=20), load_if_exists=False)

    return study


def check_params_for_duplicate(current_params: dict, study) -> bool:
    past_params = [trial.params for trial in study.trials[:-1]]
    return current_params in past_params


def clean_up_after_exception(trial_number: int, save_dir):
    if save_dir.joinpath('temp', f'unfitted_model_trial{trial_number}').exists():
        save_dir.joinpath('temp', f'unfitted_model_trial {trial_number}').unlink()


def get_mapping_name_to_class() -> dict:
    files = os.listdir('models')
    modules_mapped = {}
    for file in files:
        if file not in ['__init__.py', '__pycache__']:
            if file[-3:] != '.py':
                continue

            file_name = file[:-3]
            module_name = 'models.' + file_name
            for name, cls in inspect.getmembers(importlib.import_module(module_name), inspect.isclass):
                if cls.__module__ == module_name:
                    modules_mapped[file_name] = cls
    return modules_mapped


def preprocess_data(dependent_variable: str = None, featuresets: list = None) -> pd.DataFrame:

    usecols = [dependent_variable]

    DEMOGRAPHICS = [
        "Gender", "Age", "Income", "Education Level", "Marital Status", "Children", "Job", "Job Field", "Religion",
        "Religion Practice", # Individuelle Merkmale
        "Born in Germany", "Country of Birth", "School Enrollment Germany", "Country of School Enrollment",
        "Year of Migration to NUTS2-Region", # Migration
        "Federal State", "NUTS2-Region", "Unemployment Rate in NUTS2-Region", "Innovation Level NUTS2-Region" # Regionale Kontextdaten
    ]
    DISPOSITIONS = [
        "Time Preferences (Patience)", "Risk Preferences", "Positive Reciprocity", "Negative Reciprocity", "Altruism",
        "Trust", # Ökonomische Präferenzen / GPS
        "Care Score", "Fairness Score", "In-Group Score", "Authority Score", "Purity Score" # Moral Foundations / MFQ
    ]
    CONVICTIONS = [
        "Subjective Well-Being", "Household COVID coping", "Salary Cuts COVID19", "Corporate Innovativeness NUTS2",
        "Political Orientation", "Voting Poll", "Trust City Council", "Trust Federal Government",
        "Trust National Government", "Trust UN", "Trust EU"
    ]
    CLIMATE_OPINION = [
        "Knowledge EU Climate Politics", "Climate Joint Action", "EU Climate Protection", "Germany Climate Protection",
        "NUTS2 Climate Protection", "Climate Forecast Trustworthy", "Media Coverage Exaggerated",
        "Trust Climate Scientists", "Trust Climate Companies", # Bereinigte Climate Opinion und klimaspezifisches Vertrauen
        "Climate Extreme Weather", "Climate Scientist Disagree", "Action Single Person", "Climate Children Schooling",
        "Importance EU Climate Goal", "Climate Impact Voting Decision" # Hoher Konstrukt-Overlap / Salienz
    ]
    CLIMATE_POLICY = [
        "Approval EU Economic Advantages", "Fossil Fuels Energy Security", "Enhancing Innovations / Competitiveness",
        "Mitigation Positive Effects", "Climate Social Inequality",
    ]
    CLIMATE_SUPPORT = [
        "Funding Research", "Tax Rabates Energy Efficiency", "Import. Ambitious Goals", "Import. Energy Efficiency", # Pull- und Konsensmaßnahmen
        "Phase-Out Coal", "Energy Transition Subsidies", "Minimizing Emissions", # Regulierung und Langfristziele
        "Carbon Tax Approval", "Import. Emission Trading System" # Preisinstrumente
    ]
    CLIMATE_ACTIONS = [
        "Public Display Measure", "Donation Climate", "Volunteer Climate Action", "Discuss Politican", "Protest Action",
        "Contact News","Social Media Sharing",
    ]

    experiments_dict = {
        "DEMOGRAPHICS": DEMOGRAPHICS, "DISPOSITIONS": DISPOSITIONS, "CONVICTIONS": CONVICTIONS,
        "CLIMATE_OPINION": CLIMATE_OPINION, "CLIMATE_POLICY": CLIMATE_POLICY, "CLIMATE_SUPPORT": CLIMATE_SUPPORT,
        "CLIMATE_ACTIONS": CLIMATE_ACTIONS
    }

    featuresets_to_select = [s for s in featuresets if any(c.isupper() for c in s)]

    for featureset in featuresets_to_select:
        usecols.extend(experiments_dict[featureset])

    full_data = pd.read_csv("/Volumes/BITStorage/Workspace/Josef/Predicting-Climate-Skepticism/ClimateDeniers.csv", usecols=usecols, keep_default_na=False, na_values="")

    if "east_germany" in featuresets:
        full_data = full_data[full_data['Federal State'].isin([
            "Brandenburg", "Thuringia", "Saxony-Anhalt", "Saxony", "Mecklenburg-Western Pommerania", "Berlin"])]
    if "west_germany" in featuresets:
        full_data = full_data[full_data['Federal State'].isin([
            "Baden-Württemberg", "Bavaria", "Bremen", "Hamburg", "Hesse", "Lower Saxony", "North Rhine-Westphalia",
            "Rhineland-Palatinate", "Saarland", "Schleswig-Holstein"])]
    if "young_age" in featuresets:
        full_data = full_data[full_data['Age'] <= full_data['Age'].median()]
    if "old_age" in featuresets:
        full_data = full_data[full_data['Age'] >= full_data['Age'].median()]
    if "low_income" in featuresets:
        full_data = full_data[full_data['Income'].isin([
            '<= 200 EUR', '200 - 300 EUR', '300 - 400 EUR', '400 - 500 EUR', '500 - 625 EUR', '625 - 750 EUR',
            '750 - 875 EUR', '875 - 1000 EUR', '1000 - 1125 EUR', '1125 - 1250 EUR', '1250 - 1375 EUR'
        ])]
    if "high_income" in featuresets:
        full_data = full_data[full_data['Income'].isin([
            '1375 - 1500 EUR', '1500 - 1750 EUR', '1750 - 2000 EUR', '2000 - 2250 EUR', '2250 - 2500 EUR',
            '2500 - 2750 EUR', '2750 - 3000 EUR', '3000 - 4000 EUR', '4000 - 5000 EUR', '5000 - 7500 EUR', '>=7500 EUR'
        ])]
    if "male" in featuresets:
        full_data = full_data[full_data['Gender'] == "Male"]
    if "female" in featuresets:
        full_data = full_data[full_data['Gender'] == "Female"]
    if "non_academics" in featuresets:
        full_data = full_data[full_data['Education Level'].isin([
            "No degree", "Secondary School", "Middle School", "High School Diploma", "Apprenticeship"])]
    if "academics" in featuresets:
        full_data = full_data[full_data['Education Level'].isin([
            "College", "Doctorate, Habilitation"])]

    full_data = encode_data(full_data, featuresets, dependent_variable)
    full_data.columns = full_data.columns.str.replace("_", " ")

    dataset_dir = pathlib.Path("datasets/preprocessed")
    dataset_dir.mkdir(parents=True, exist_ok=True)
    full_data.to_csv(dataset_dir.joinpath(f"{dependent_variable}_{''.join(featuresets)}.csv"), index=False)

    return full_data


def impute_data(train: pd.DataFrame = None, test: pd.DataFrame = None):

    imputer = sklearn.impute.SimpleImputer(strategy="most_frequent").fit(train)
    train_imp = pd.DataFrame(imputer.transform(train))
    test_imp = pd.DataFrame(imputer.transform(test))
    train_imp.columns = train.columns
    train_imp.index = train.index
    test_imp.columns = test.columns
    test_imp.index = test.index

    return train_imp, test_imp

def compute_shap(final_model, train_val, test, dependent_variable):
  X_train_val = train_val.drop(dependent_variable, axis=1)
  X_test = test.drop(dependent_variable, axis=1)

  masker = shap.maskers.Independent(X_train_val)

  explainer = shap.Explainer(final_model.predict, masker)
  shap_values = explainer(X_test)

  return shap_values

def standardize_data(train, test, dependent_variable):
    column_names = train.columns
    cat_columns = column_names[train.isin([0, 1]).all()].tolist()
    column_names = column_names.tolist().copy()
    column_names.remove(dependent_variable)
    num_columns = list(set(column_names) - set(cat_columns))
    new_column_names = num_columns + cat_columns + [dependent_variable]
    if len(num_columns) > 1:
        scaler = sklearn.preprocessing.StandardScaler()
        scaler = scaler.fit(X=train[num_columns])
        train = pd.DataFrame(
            np.concatenate(
                (scaler.transform(train[num_columns]),
                 train[cat_columns].to_numpy(),
                 train[dependent_variable].to_frame().to_numpy()), axis=1),
            columns=new_column_names)
        test = pd.DataFrame(
            np.concatenate(
                (scaler.transform(test[num_columns]),
                 test[cat_columns].to_numpy(),
                 test[dependent_variable].to_frame().to_numpy()), axis=1),
            columns=new_column_names)
    return train, test

