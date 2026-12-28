import pathlib
import pandas as pd
import utils

def run():

    df = pd.read_csv(utils.DEFAULT_DATA_PATH, usecols=["Trend", "Attribution", "Impact"], keep_default_na=False, na_values="")
    trend_order = ["Completely disagree", "Rather disagree", "Rather agree", "Completely agree"]
    impact_order = ["Very low", "Rather low", "Rather high", "Very high"]

    dvs = pd.DataFrame({
        "Trend": pd.Categorical(df["Trend"], categories=trend_order, ordered=True).codes,
        "Attribution": pd.Categorical(df["Attribution"], categories=trend_order, ordered=True).codes,
        "Impact": pd.Categorical(df["Impact"], categories=impact_order, ordered=True).codes,
    })

    out_dir = pathlib.Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    dvs.corr(method="spearman").to_csv(out_dir / "dv_corr_spearman.csv")
    dvs.corr(method="kendall").to_csv(out_dir / "dv_corr_kendall_tau_b.csv")
    dvs.corr(method="pearson").to_csv(out_dir / "dv_corr_pearson.csv")