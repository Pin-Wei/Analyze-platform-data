#!/usr/bin/env python3

import os
import json
import argparse
import functools
import warnings
from dataclasses import dataclass, field

import numpy as np # pyright: ignore[reportMissingImports]
import pandas as pd
import joblib # pyright: ignore[reportMissingImports]
import optuna # pyright: ignore[reportMissingImports]
import optunahub # pyright: ignore[reportMissingImports]
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit, KFold, StratifiedKFold
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, r2_score

from utils import get_all_platform_features, get_selected_platform_features # pyright: ignore[reportMissingImports]

warnings.filterwarnings("ignore")


class Config:
    def __init__(self, args):
        self.model_type = {
            1: "ElasticNet"
        }[args.model_type]
        self.test_ratio = args.test_ratio
        self.k_folds = args.k_folds
        self.stratify_group_col = "Gender"
        self.seed = np.random.randint(0, 10000) if args.seed is None else args.seed
        self.opt_trial_num = 100
        self.apply_pca = False
        self.y_col = "MoCA"
        self.feature_cols = {
            0: ["Age", "IsFemale", "Education"], 
            1: get_all_platform_features(), 
            2: get_selected_platform_features(), 
            3: ["Age", "IsFemale", "Education"] + get_all_platform_features(), 
            4: ["Age", "IsFemale", "Education"] + get_selected_platform_features()
        }[args.feature_set]
        self.skip_modeling = False
        self.setup_paths(args)

    def setup_paths(self, args):
        self.moca_xlsx_path = os.path.join("data", "tidy_predicted_results_260427_MoCA.xlsx")
        self.moca_json_path = os.path.join("data", "NHRI_data.json")
        self.plat_csv_path = os.path.join("..", "..", "Age_pred_server", "server", "predicted_results", "tidy_predicted_results.csv")
        self.merged_csv_path = os.path.join("data", "merged_df.csv")
        self.out_dir = os.path.join("results", f"mdl-{args.model_type}_feat-{args.feature_set}_tr-{args.test_ratio}_kf-{args.k_folds}")
        if os.path.exists(self.out_dir) and not args.overwrite:
            ans = input(f"Output directory '{self.out_dir}' already exists. Do you want to overwrite it? (y/n): ")
            if ans.lower() == "y":
                print(f"Overwriting existing directory '{self.out_dir}'...")
            else:
                ans = input("Do you just want to make summary of existing results? (y/n): ")
                if ans.lower() == "y":
                    print("Skipping modeling and using existing results to make summary...")
                    self.skip_modeling = True
                else:
                    print("Exiting without overwriting.")
                    exit(0)
        self.dm_path = os.path.join(self.out_dir, "data_manager.pkl")
        self.imputer_path = os.path.join(self.out_dir, "imputer.pkl")
        self.scaler_path = os.path.join(self.out_dir, "scaler.pkl")
        self.reducer_path = os.path.join(self.out_dir, "reducer.pkl")
        self.records_path = os.path.join(self.out_dir, "config_and_results.json")
        self.model_path_template = os.path.join(self.out_dir, "model_fold-{}.pkl")
        self.coefs_path_template = os.path.join(self.out_dir, "feature_importance_fold-{}.csv")
        self.preds_path = os.path.join(self.out_dir, "predictions.csv")
        self.res_summ_file = os.path.join(self.out_dir, "results_summary.xlsx")


@dataclass()
class DataManager:
    # Required:
    df: pd.DataFrame
    y_col: str
    feature_cols: list[str]
    test_ratio: float
    k_folds: int
    seed: int

    # Optional: 
    stratify_group_col: str = None # pyright: ignore[reportAssignmentType]
    scaler_path: str = None # pyright: ignore[reportAssignmentType]
    imputer_path: str = None # pyright: ignore[reportAssignmentType]
    impute_data: bool = False
    impute_strategy: str = "median"
    reducer_path: str = None    # pyright: ignore[reportAssignmentType]
    reduce_feat: bool = False
    n_components: int | float | str = "mle"

    # Internally generated:
    df_trainval: pd.DataFrame = field(init=False, repr=False)
    df_test: pd.DataFrame = field(init=False, repr=False)
    scaler: StandardScaler = field(init=False, repr=False)
    imputer: SimpleImputer = field(init=False, repr=False)
    train_val_indices: dict[int, tuple[np.ndarray, np.ndarray]] = field(init=False, repr=False)

    def __post_init__(self):
        if self.test_ratio > 0:
            self.df_trainval, self.df_test = self._split_trainval_test()
        else:
            self.df_trainval = self.df.copy()
            self.df_test = pd.DataFrame()

        if self.impute_data:
            self.imputer = self._feature_imputing()

        self.scaler = self._feature_scaling()

        if self.reduce_feat:
            self.reducer = self._feature_reducing()

        self.train_val_indices = self._split_train_val()

    def _split_trainval_test(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        if self.stratify_group_col:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=self.test_ratio, random_state=self.seed)
            trainval_idx, test_idx = next(sss.split(self.df.index, self.df[self.stratify_group_col]))
        else:
            ss = ShuffleSplit(n_splits=1, test_size=self.test_ratio, random_state=self.seed)
            trainval_idx, test_idx = next(ss.split(self.df.index))
        return (
            self.df.iloc[trainval_idx, :].reset_index(drop=True).copy(), 
            self.df.iloc[test_idx, :].reset_index(drop=True).copy()
        ) # pyright: ignore[reportReturnType]

    def _feature_imputing(self) -> SimpleImputer:
        if self.imputer_path:
            if not os.path.exists(self.imputer_path):
                raise FileNotFoundError(f"File Not Found: {self.imputer_path}")
            imputer = joblib.load(self.imputer_path)
        else:
            imputer = SimpleImputer(strategy=self.impute_strategy)
            imputer.fit(self.df_trainval.loc[:, self.feature_cols])
        self.df_trainval.loc[:, self.feature_cols] = imputer.transform(self.df_trainval.loc[:, self.feature_cols])
        if self.test_ratio > 0:
            self.df_test.loc[:, self.feature_cols] = imputer.transform(self.df_test.loc[:, self.feature_cols])
        return imputer
    
    def _feature_scaling(self) -> StandardScaler:
        cols = [ c for c in self.feature_cols if c not in ["IsFemale"] ]
        if self.scaler_path:
            if not os.path.exists(self.scaler_path):
                raise FileNotFoundError(f"File Not Found: {self.scaler_path}")
            scaler = joblib.load(self.scaler_path)
        else:
            scaler = StandardScaler()
            scaler.fit(self.df_trainval.loc[:, cols])
        self.df_trainval.loc[:, cols] = scaler.transform(self.df_trainval.loc[:, cols])
        if self.test_ratio > 0:
            self.df_test.loc[:, cols] = scaler.transform(self.df_test.loc[:, cols])
        return scaler

    def _feature_reducing(self):
        if self.reducer_path:
            if not os.path.exists(self.reducer_path):
                raise FileNotFoundError(f"File Not Found: {self.reducer_path}")
            reducer = joblib.load(self.reducer_path)
        else:
            reducer = PCA(n_components=self.n_components)
            reducer.fit(self.df_trainval.loc[:, self.feature_cols])
        X_trainval = reducer.transform(self.df_trainval.loc[:, self.feature_cols].to_numpy())
        X_test = reducer.transform(self.df_test.loc[:, self.feature_cols].to_numpy())
        self.feature_cols = [ f"PC{x+1}" for x in range(X_trainval.shape[1]) ]
        self.df_trainval.loc[:, self.feature_cols] = X_trainval
        if self.test_ratio > 0:
            self.df_test.loc[:, self.feature_cols] = X_test
        return reducer

    def _split_train_val(self) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        if self.stratify_group_col:
            skf = StratifiedKFold(n_splits=self.k_folds, shuffle=True, random_state=self.seed)
            g = skf.split(self.df_trainval.index, self.df_trainval[self.stratify_group_col])
        else:
            kf = KFold(n_splits=self.k_folds, shuffle=True, random_state=self.seed)
            g = kf.split(self.df_trainval.index)
        return {
            n+1: (tr_idx, va_idx) for n, (tr_idx, va_idx) in enumerate(g)
        }

    def get_fold_data(self, fold: int) -> dict[str, pd.DataFrame | pd.Series]:
        tr_idx, va_idx = self.train_val_indices[fold]
        return{
            "sid_train": self.df_trainval.loc[tr_idx, "SID"],
            "X_train": self.df_trainval.loc[tr_idx, self.feature_cols],
            "y_train": self.df_trainval.loc[tr_idx, self.y_col],
            "sid_val": self.df_trainval.loc[va_idx, "SID"], 
            "X_val": self.df_trainval.loc[va_idx, self.feature_cols],
            "y_val": self.df_trainval.loc[va_idx, self.y_col]
        }

    @property
    def test_data(self) -> dict[str, pd.DataFrame | pd.Series]:
        if self.test_ratio > 0:
            return {
                "sid": self.df_test["SID"], 
                "X": self.df_test.loc[:, self.feature_cols],
                "y": self.df_test.loc[:, self.y_col]
            }
        else:
            return {}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model_type", type=int, default=1, choices=[1], 
                        help="Model type. (1: ElasticNet.)")
    parser.add_argument("-f", "--feature_set", type=int, default=1, choices=[0, 1, 2, 3, 4],
                        help="Feature set. (0: Health features, 1: All platform features, 2: Selected platform features, 3: Health + All platform features, 4: Health + Selected platform features)")
    parser.add_argument("-tr", "--test_ratio", type=float, default=0.2,
                        help="Ratio of the dataset to be used as test set.")
    parser.add_argument("-kf", "--k_folds", type=int, default=5,
                        help="Number of folds for cross-validation.")
    parser.add_argument("-s", "--seed", type=int, default=None, 
                        help="Random seed. If not provided, a random seed will be generated.")
    parser.add_argument("-o", "--overwrite", action="store_true", 
                        help="Overwrite output directory if it already exists.")
    return parser.parse_args()


def ckeck_if_file_exists(func: callable):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        fp = kwargs.get("out_file") if "out_file" in kwargs else args[1]
        ovr = kwargs.get("overwrite") if "overwrite" in kwargs else args[2] if len(args) > 2 else False
        if os.path.exists(fp) and not ovr:
            ans = input(f"\nOutput file '{fp}' already exists. Do you want to overwrite it? (y/n): ")
            if ans.lower() != "y":
                print("Skipping ...")
                return # skip the function
            else:
                print("Overwriting ...")
        return func(*args, **kwargs)

    return wrapper


def load_data(config: Config) -> pd.DataFrame:
    def prep_moca_data(xlsx_fp: str, json_fp: str) -> pd.DataFrame:
        '''
        Loads MoCA, Gender, and Education information for each participant for Session 1.
        If the JSON file already exists, it loads the data from there. 
        Otherwise, it reads from the Excel file, processes the data, and saves it as a JSON file for future use.
        '''
        if os.path.exists(json_fp):
            return pd.read_json(json_fp, orient="index")

        df = pd.read_excel(xlsx_fp, usecols=["SID", "Session", "MoCA_問卷", "性別_問卷", "教育程度_問卷"])
        df = df.query("Session == 1")
        df.drop(columns=["Session"], inplace=True)
        df.dropna(how="any", inplace=True)
        df.rename(columns={
            "MoCA_問卷": "MoCA", 
            "性別_問卷": "Gender", 
            "教育程度_問卷": "Education"
        }, inplace=True)
        df["Gender"].replace({"男": "M", "女": "F"}, inplace=True)
        df.set_index("SID", inplace=True)
        df.to_json(json_fp, orient="index")
        return df

    def prep_platform_data(csv_fp: str) -> pd.DataFrame:
        '''
        Loads platform features for each participant from the CSV file
        '''
        df = pd.read_csv(csv_fp)
        df = df.query("Session == 1")
        df.drop(columns=["Date", "Session", "Name", "PAD", "Corrected PAD", "Avg"], inplace=True)
        domains_map = {
            "工作記憶": "WorkMem", 
            "情節記憶": "EpisMem", 
            "語言理解": "LangComp", 
            "語言產出": "LangProd", 
            "動作": "Motor"
        }
        df.rename(columns=domains_map, inplace=True)
        df.loc[:, list(domains_map.values())] = df.loc[:, list(domains_map.values())].replace(-1, np.nan)
        df.set_index("SID", inplace=True)
        return df

    if os.path.exists(config.merged_csv_path):
        return pd.read_csv(config.merged_csv_path)

    moca_data = prep_moca_data(config.moca_xlsx_path, config.moca_json_path)
    moca_data["IsFemale"] = (moca_data["Gender"] == "F").astype(int)
    plat_data = prep_platform_data(config.plat_csv_path)
    merged_df = pd.merge(moca_data, plat_data, how="left", left_index=True, right_index=True)
    merged_df.reset_index(inplace=True)
    merged_df.rename(columns={"index": "SID"}, inplace=True)
    merged_df.to_csv(config.merged_csv_path, index=False)
    
    return merged_df


def proc_data(df: pd.DataFrame, config: Config) -> DataManager:
    kwargs = {}
    if config.model_type == "ElasticNet":
        kwargs["impute_data"] = True
    if config.stratify_group_col:
        kwargs["stratify_group_col"] = config.stratify_group_col
    if config.apply_pca:
        kwargs["reduce_feat"] = config.apply_pca

    # Createe and save the DataManager instance, which handled data splitting and feature engineering.
    dm = DataManager(
        df=df, 
        y_col="MoCA", 
        feature_cols=config.feature_cols, 
        test_ratio=config.test_ratio, 
        k_folds=config.k_folds, 
        seed=config.seed, 
        **kwargs
    )
    joblib.dump(dm, config.dm_path)

    # Save the feature transformer(s) for future use if they exist.
    if hasattr(dm, "imputer"): 
        joblib.dump(dm.imputer, config.imputer_path)
    if hasattr(dm, "scaler"):
        joblib.dump(dm.scaler, config.scaler_path)
    if hasattr(dm, "reducer"): 
        joblib.dump(dm.reducer, config.reducer_path)

    return dm


def build_model(model_type, params):
    if model_type == "ElasticNet":
        return ElasticNet(
            alpha=params["alpha"],
            l1_ratio=params["l1_ratio"],
            random_state=params["seed"]
        )


def optimize_hyperparameters(dm, model_type, opt_trial_num, seed):
    def _objective(trial, dm):
        if model_type == "ElasticNet":
            params = {
                "alpha": trial.suggest_float("alpha", 1e-5, 1.0, log=True),
                "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0), 
                "seed": seed
            }
        model = build_model(model_type, params)
        mae_list = []
        for k in range(1, dm.k_folds+1):
            data = dm.get_fold_data(k)
            model.fit(data["X_train"], data["y_train"])
            y_val_pred = model.predict(data["X_val"])
            mae = mean_absolute_error(data["y_val"], y_val_pred)
            mae_list.append(mae)
        return np.mean(mae_list)

    module = optunahub.load_module(package="samplers/auto_sampler")
    study = optuna.create_study(direction="minimize", sampler=module.AutoSampler(seed=seed))
    study.optimize(
        lambda trial: _objective(trial, dm), 
        n_trials=opt_trial_num, 
        show_progress_bar=True
    )
    best_params = study.best_params
    best_params.update({"seed": seed})
    
    return best_params


def train_and_eval(dm, config):
    best_params = optimize_hyperparameters(dm, config.model_type, config.opt_trial_num, config.seed)

    results = {}
    for k in range(1, dm.k_folds+1):
        data = dm.get_fold_data(k)
        model = build_model(config.model_type, best_params)
        model.fit(data["X_train"], data["y_train"])
        y_train_pred = model.predict(data["X_train"])
        mae_train = mean_absolute_error(data["y_train"], y_train_pred)
        r2_train = r2_score(data["y_train"], y_train_pred)
        y_val_pred = model.predict(data["X_val"])
        mae_val = mean_absolute_error(data["y_val"], y_val_pred)
        r2_val = r2_score(data["y_val"], y_val_pred)

        # Save the model and coefficients for this fold
        joblib.dump(model, config.model_path_template.format(k))
        coefs = pd.Series(model.coef_, index=model.feature_names_in_)
        coefs.sort_values(key=abs, ascending=False, inplace=True)
        coefs.to_csv(config.coefs_path_template.format(k), header=False)

        results[k] = {
            "model": model, 
            "sid_train": data["sid_train"].tolist(), 
            "y_train": data["y_train"].tolist(),
            "y_train_pred": y_train_pred.tolist(), 
            "mae_train": mae_train, 
            "r2_train": r2_train, 
            "sid_val": data["sid_val"].tolist(), 
            "y_val": data["y_val"].tolist(),
            "y_val_pred": y_val_pred.tolist(), 
            "mae_val": mae_val, 
            "r2_val": r2_val
        }

    # Save config information to the records dictionary
    records = { k: v for k, v in config.__dict__.items() if not k.endswith("_path") and k != "skip_modeling" }

    # Find the best model based on validation MAE 
    best_k = min(results, key=lambda k: results[k]["mae_val"])
    records["best_k"] = best_k

    # Evaluate the best model on the test set if it exists
    if config.test_ratio > 0: 
        best_model = results[best_k]["model"]
        y_test_pred = best_model.predict(dm.test_data["X"])
        mae_test = mean_absolute_error(dm.test_data["y"], y_test_pred)
        r2_test = r2_score(dm.test_data["y"], y_test_pred)
        records["mae_test"] = mae_test
        records["r2_test"] = r2_test

        # Save predictions along with true values and SIDs to CSV
        predictions = pd.concat([
            pd.DataFrame({
                "SID": dm.test_data["sid"], 
                "set": "test", 
                "y_true": dm.test_data["y"], 
                "y_pred": y_test_pred
            }),
            pd.DataFrame({
                "SID": results[best_k]["sid_train"],
                "set": "train", 
                "y_true": results[best_k]["y_train"],
                "y_pred": results[best_k]["y_train_pred"]
            }), 
            pd.DataFrame({
                "SID": results[best_k]["sid_val"],
                "set": "val", 
                "y_true": results[best_k]["y_val"],
                "y_pred": results[best_k]["y_val_pred"]
            })
        ], ignore_index=True)
        predictions.to_csv(config.preds_path, index=False)

    # Finally, add results of all folds to the records and save it as JSON
    records["cv_results"] = { k: { kk: vv for kk, vv in v.items() if kk != "model" } for k, v in results.items() }
    with open(config.records_path, "w") as f:
        json.dump(records, f)


@ckeck_if_file_exists
def summarize_results(config, out_file: str, overwrite: bool = False):
    '''
    Summarize the modeling results from the JSON records file and save it to an Excel file.
    The summary includes:
    1. Config information (model type, feature set, test ratio, number of folds, random seed) and the best fold number.
    2. Performance metrics (MAE and R2) for each fold and their mean and standard deviation (SD) across folds
       in the training and validation sets.
    3. Performance metrics (MAE and R2) for the test set if it exists.
    4. Feature importance (coefficients) for each foldacross folds and their mean and SD across folds.
    '''
    with open(config.records_path, "r") as f:
        records = json.load(f)

    tbl_1 = pd.DataFrame.from_dict({
        k: v for k, v in records.items() 
        if k not in ["feature_cols", "y_col", "cv_results"]
        and "path" not in k
        and "dir" not in k
    }, orient="index", columns=["Value"])

    tbl_2 = pd.DataFrame.from_dict({
        f"Fold {k}": {
            "MAE Train": v["mae_train"], 
            "R2 Train": v["r2_train"], 
            "MAE Val": v["mae_val"], 
            "R2 Val": v["r2_val"]
        } for k, v in records["cv_results"].items()
    }, orient="index")
    tbl_2.loc["Mean"] = tbl_2.mean()
    tbl_2.loc["SD"] = tbl_2.std()

    if "mae_test" in records and "r2_test" in records:
        write_tbl_3 = True
        tbl_3 = pd.DataFrame.from_dict({
            "MAE Test": records["mae_test"], 
            "R2 Test": records["r2_test"]
        }, orient="index", columns=["Value"])
    else:
        write_tbl_3 = False

    coefs_series_list = []
    for k in range(1, config.k_folds+1):
        coefs_series = pd.read_csv(config.coefs_path_template.format(k), header=None, index_col=0).squeeze("columns")
        coefs_series.name = f"Fold {k}"
        coefs_series_list.append(coefs_series)
    tbl_4 = pd.concat(coefs_series_list, axis=1)
    tbl_4["Mean"] = tbl_4.mean(axis=1)
    tbl_4["SD"] = tbl_4.std(axis=1)
    tbl_4.sort_values(by="Mean", key=abs, ascending=False, inplace=True)

    with pd.ExcelWriter(out_file) as writer:
        tbl_1.to_excel(writer, sheet_name="config_info")
        tbl_2.to_excel(writer, sheet_name="train_val_performance")
        if write_tbl_3:
            tbl_3.to_excel(writer, sheet_name="test_performance")
        tbl_4.to_excel(writer, sheet_name="feature_importance")


def main():
    args = parse_args()
    config = Config(args)
    os.makedirs(config.out_dir, exist_ok=True)

    df = load_data(config)

    if not config.skip_modeling:
        dm = proc_data(df, config)
        train_and_eval(dm, config)

    summarize_results(config, config.res_summ_file, args.overwrite)

    print("\nDone!\n")


if __name__ == "__main__":
    main()