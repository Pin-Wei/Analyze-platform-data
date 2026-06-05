#!/usr/bin/env python3

import os
import argparse

import numpy as np
import pandas as pd
import pingouin as pg
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import fdrcorrection

from predict_moca import load_data, ckeck_if_file_exists
from utils import get_all_platform_features, parse_feature_names


class Config:
    def __init__(self, args):
        self.moca_xlsx_path = os.path.join("data", "tidy_predicted_results_260427_MoCA.xlsx")
        self.moca_json_path = os.path.join("data", "NHRI_data.json")
        self.plat_csv_path = os.path.join("..", "..", "Age_pred_server", "server", "predicted_results", "tidy_predicted_results.csv")
        self.merged_csv_path = os.path.join("data", "merged_df.csv")
        self.demo_ols_file = os.path.join("results", "demo_ols_results.csv")
        self.desc_stats_file = os.path.join("results", "descriptive_stats.xlsx")
        self.corr_res_file = os.path.join("results", "corr_with_moca.xlsx")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--overwrite", action="store_true", 
                        help="Overwrite output CSV file if it already exists.")
    return parser.parse_args()


@ckeck_if_file_exists
def make_desc_stats_file(df: pd.DataFrame, out_file: str, overwrite: bool = False):
    '''
    Generate descriptive statistics tables and save to an Excel file with multiple sheets:
    1. Counts and percentages of female and male participants
    2. Descriptive statistics for MoCA, Age, and Education
    3. Number of missing values for each task
    4. Number of missing values for each feature (only those with missing values)
    '''
    N = df.shape[0]
    N_female = df["IsFemale"].sum()
    tbl_1 = pd.DataFrame.from_dict({
        "Female": N_female, 
        "Male": N - N_female, 
        "Total": N
    }, orient="index", columns=["Count"])
    tbl_1["%"] = tbl_1["Count"] / N 

    tbl_2 = df.loc[:, ["MoCA", "Age", "Education"]].describe().T
    tbl_2 = tbl_2.loc[:, ["mean", "50%", "min", "max", "std"]]
    tbl_2.rename(columns={"50%": "median"}, inplace=True)

    missings = df.loc[:, get_all_platform_features()].isna().sum()
    tbl_3 = pd.DataFrame.from_dict({
        "task": [ task for _, task, _ in parse_feature_names(missings.index.tolist()) ], 
        "n": missings.values
    }).groupby("task")["n"].agg(["count", "mean"])

    tbl_4 = missings[missings > 0]

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with pd.ExcelWriter(out_file, engine="openpyxl") as writer:
        tbl_1.to_excel(writer, sheet_name="counts")
        tbl_2.to_excel(writer, sheet_name="descriptives")
        tbl_3.to_excel(writer, sheet_name="missing_per_task")
        tbl_4.to_excel(writer, sheet_name="missing_per_feature")

    print(f"\nDescriptive statistics saved to: '{out_file}'")


def run_ols(df: pd.DataFrame, features: list[str], y: str, out_file: str) -> pd.DataFrame:
    if out_file is None:
        print("\nNo output file provided for OLS results. Skipping OLS regression.")
        return None
    
    df = df.loc[:, features + [y]].dropna()
    X = sm.add_constant(df[features])
    model = sm.OLS(df[y], X).fit()

    ols_results = {}
    for feat in features:
        ols_results[feat] = {
            "ols_coef": model.params[feat],
            "ols_se": model.bse[feat],
            "ols_t": model.tvalues[feat],
            "ols_p": model.pvalues[feat]
        }

    ols_df = pd.DataFrame({
        "ols_rsq": model.rsquared,
        "ols_adj_rsq": model.rsquared_adj,
        "ols_fstat": model.fvalue,
        "ols_f_p": model.f_pvalue,
        "ols_const": model.params["const"]
    }, index=[0])
    ols_df.to_csv(out_file, index=False)
    print(f"\nOLS regression results saved to: '{out_file}'")

    return ols_results


def calc_corrwith(df: pd.DataFrame, features: list[str], y: str, 
                  covars: list[str] = None, calc_q: bool = False, ols_results: dict = None) -> pd.DataFrame:
    if ols_results:
        assert set(ols_results.keys()) == set(features), "OLS results must be provided for all features."

    stats_df_list = []
    for feat in features:
        if feat in get_all_platform_features():
            domain, task, measure = parse_feature_names(feat)
            stats_dict = {"domain": domain, "task": task, "measure": measure}
        else:
            stats_dict = {}

        sub_df = df.loc[:, [feat, y]].dropna()
        x_vals = sub_df[feat].values
        y_vals = sub_df[y].values

        pearson_stats = pg.corr(x_vals, y_vals) # method="pearson" by default
        n = pearson_stats["n"].values[0]
        r = pearson_stats["r"].values[0]
        ci = pearson_stats["CI95%"].values[0]
        p_r = pearson_stats["p-val"].values[0]
        power = pearson_stats["power"].values[0]

        rho, p_s = stats.spearmanr(x_vals, y_vals)
        m, c = np.polyfit(x_vals, y_vals, 1)
        F_val = r**2 / (1 - r**2) * (n - 2)
        p_F = 1 - stats.f.cdf(F_val, 1, n-2)

        stats_dict.update({
            "N": n, 
            "r": r, 
            "ci95_lo": ci[0],
            "ci95_hi": ci[1],
            "p": p_r, 
            "power": power,
            "spearman_rho": rho, 
            "spearman_p": p_s, 
            "constant": c, 
            "slope": m, 
            "F": F_val, 
            "F_p": p_F
        })

        if covars:
            partial_stats = pg.partial_corr(data=df, x=feat, y=y, covar=covars) # method="pearson" by default
            stats_dict.update({
                # "partial_n": partial_stats["n"].values[0], # should be the same as n
                "partial_r": partial_stats["r"].values[0], 
                "partial_p": partial_stats["p-val"].values[0]
            })

        if ols_results:
            stats_dict.update(ols_results[feat])

        stats_df_list.append(pd.DataFrame(stats_dict, index=[feat]))

    stats_df = pd.concat(stats_df_list)
    stats_df.sort_values("r", ascending=False, inplace=True)

    if calc_q:
        p_idx = stats_df.columns.get_loc("p")
        stats_df.insert(p_idx + 1, "p_fdr", fdrcorrection(stats_df["p"])[1]) 

    return stats_df


@ckeck_if_file_exists
def make_corr_res_file(df: pd.DataFrame, out_file: str, out_file_opt: str = None, overwrite: bool = False):
    '''
    Calculate correlation between MoCA and:
    1. Demographics: Age, Education, IsFemale
    2. Raw platform features (+ controlling for demographics that are significantly correlated with MoCA)
    3. Derived features: Brain Age, WorkMem, EpisMem, LangComp, LangProd, Motor
    '''
    ols_results = run_ols(df, ["Age", "Education", "IsFemale"], "MoCA", out_file=out_file_opt)
    tbl_1 = calc_corrwith(df, ["Age", "Education", "IsFemale"], "MoCA", ols_results=ols_results)
    covars = tbl_1.query("p < 0.05").index.tolist() # only control for significant demographics
    tbl_2 = calc_corrwith(df, get_all_platform_features(), "MoCA", covars=covars, calc_q=True)
    df["Corrected PAD"] = df["Brain Age"] - df["Age"]
    tbl_3 = calc_corrwith(df, ["Brain Age", "Corrected PAD", "WorkMem", "EpisMem", "LangComp", "LangProd", "Motor"], "MoCA", covars=covars, calc_q=True)

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with pd.ExcelWriter(out_file, engine="openpyxl") as writer:
        tbl_1.to_excel(writer, sheet_name="demographics")
        tbl_2.to_excel(writer, sheet_name="raw_features")
        tbl_3.to_excel(writer, sheet_name="derived_features")

    print(f"\nCorrelation results saved to: '{out_file}'")


def main():
    args = parse_args()
    config = Config(args)

    df = load_data(config)
    make_desc_stats_file(df, out_file=config.desc_stats_file, overwrite=args.overwrite)
    make_corr_res_file(df, out_file=config.corr_res_file, out_file_opt=config.demo_ols_file, overwrite=args.overwrite)
    print("\nDone.\n")


if __name__ == "__main__":
    main()
