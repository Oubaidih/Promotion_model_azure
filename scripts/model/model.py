from __future__ import annotations
import argparse
import itertools
import logging
import random
import sys
import warnings
import os
import joblib
import numpy as np
import pandas as pd
import pulp
import statsmodels.api as sm
from azureml.core import Run
from numpy import ndarray
from helpers import fitted_vs_actuals_plot, mad, mape, residuals_plot

warnings.simplefilter(action="ignore", category=FutureWarning)

logging.basicConfig(
    format="%(asctime)s %(levelname)-8s [%(name)s]: %(message)s",
    level=logging.INFO,
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("model.model")


class PromotionModel:
    def __init__(self, *, run: Run = None) -> None:
        self.run = run or Run.get_context()
        self.params = None
        self.ols_models = dict()  # Picklable version of OLS results
        self.lp = None            # Will be cleaned before save
        self.solution = None
        self.train_data = None
        self.validation_data = None

    def fit(self, df: pd.DataFrame) -> None:
        self.params = df.groupby("cat").apply(self.get_params, log=True)
        self.solution = self.optimize_promo(self.params)

    # ----------------------------------------------------------------------
    # MODEL SERIALIZATION FIX
    # ----------------------------------------------------------------------
    def _remove_data(self):
        """Remove or sanitize all objects that cannot be pickled."""
        # REMOVE AzureML Run object (contains locks, threads, HTTP sessions)
        if hasattr(self, "run"):
            self.run = None
        # REMOVE Pulp objects (contain locks)
        if hasattr(self, "lp"):
            self.lp = None
        # REMOVE raw OLS objects (statsmodels not picklable)
        if hasattr(self, "ols_models"):
            cleaned = {}
            for k, v in self.ols_models.items():
                if isinstance(v, dict):
                    cleaned[k] = v
                else:
                    cleaned[k] = None
            self.ols_models = cleaned
        # Remove training datasets
        if hasattr(self, "train_data"):
            self.train_data = None
        if hasattr(self, "validation_data"):
            self.validation_data = None
        # Sanitize __dict__ to remove any AzureML artifacts
        for key in list(self.__dict__.keys()):
            val = self.__dict__[key]
            if "azureml" in str(type(val)).lower():
                self.__dict__[key] = None

    def save(self, path: str) -> None:
        """Serialize and save the model object."""
        self._remove_data()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        print(f"Model saved to {path}")

    @staticmethod
    def load(path: str):
        return joblib.load(path)

    # ----------------------------------------------------------------------
    # Model responsiveness per category
    # ----------------------------------------------------------------------
    def get_params(self, data: pd.DataFrame, *, log: bool = False) -> ndarray:
        y = data["profit"]
        x = data[["discounts", "ads"]]
        x = sm.add_constant(x)
        ols = sm.OLS(y, x)
        result = ols.fit()
        params = result.params[["const", "discounts", "ads"]]

        if log:
            counts, edges = np.histogram(result.resid, bins="auto")
            self.run.log_residuals(
                name=f"{data.name} Residuals",
                value={
                    "schema_type": "residuals",
                    "schema_version": "1.0.0",
                    "data": {"bin_edges": edges.tolist(), "bin_counts": counts.tolist()},
                },
            )
            self.run.log_row(
                name="OLS results",
                description="OLS results",
                category=data.name,
                const=params.const,
                discounts_coeff=params.discounts,
                ads_coeff=params.ads,
                aic=result.aic,
                bic=result.bic,
                llf=result.llf,
                rsquared=result.rsquared,
                rsquared_adj=result.rsquared_adj,
                mape=mape(y, result.fittedvalues),
                mad=mad(y, result.fittedvalues),
            )
            self.run.log_image(
                name=f"{data.name} Residuals",
                plot=residuals_plot(result.resid, data.name),
            )
            self.run.log_image(
                name=f"{data.name} Fitted vs Actuals",
                plot=fitted_vs_actuals_plot(result.fittedvalues, y, data.name),
            )
            # Store picklable subset of OLS result
            self.ols_models[data.name] = {
                "params": result.params.to_dict(),
                "aic": result.aic,
                "bic": result.bic,
                "llf": result.llf,
                "rsquared": result.rsquared,
                "rsquared_adj": result.rsquared_adj,
            }

        return params

    # ----------------------------------------------------------------------
    # Optimization LP
    # ----------------------------------------------------------------------
    def optimize_promo(self, promo: pd.DataFrame) -> pd.DataFrame:
        lp = pulp.LpProblem("opt", pulp.LpMinimize)
        discounts = [
            pulp.LpVariable(str(promo.index[i]) + "_d", 0, 0.3, cat="Continuous")
            for i in range(len(promo))
        ]
        ads = [
            pulp.LpVariable(str(promo.index[i]) + "_a", 0, 3, cat="Integer")
            for i in range(len(promo))
        ]

        d_rates = promo["discounts"].values
        a_rates = promo["ads"].values

        lp += -(sum(d * dr for d, dr in zip(discounts, d_rates))
                + sum(a * ar for a, ar in zip(ads, a_rates)))

        for i, j, k in itertools.permutations(ads, 3):
            lp += pulp.lpSum([i, j, k]) <= 7
        for i, j, k in itertools.permutations(discounts, 3):
            lp += pulp.lpSum([i, j, k]) <= 0.7
        lp += pulp.lpSum(ads) <= len(ads) + 3

        lp.solve()
        self.run.log(
            name="LP Objective Function",
            value=pulp.value(lp.objective),
            description="Value of the LP objective function",
        )

        solution = [(v.name, v.varValue) for v in lp.variables()]
        for var_name, var_value in solution:
            self.run.log_row(
                name="LP Solution",
                description="Optimal solution parameters",
                var_name=var_name,
                var_value=var_value,
            )

        return pd.DataFrame.from_records(solution, columns=["var", "val"])

    def evaluate_promo(self) -> float:
        no_promo_profit = sum(self.params["const"])
        ad_params = self.solution[self.solution["var"].str[-1] == "a"]
        dis_params = self.solution[self.solution["var"].str[-1] == "d"]
        ad_profit = sum(ad_params["val"].values * self.params["ads"].values)
        dis_profit = sum(dis_params["val"].values * self.params["discounts"].values)
        promo_profit = no_promo_profit + ad_profit + dis_profit
        return promo_profit / no_promo_profit

    def pred_profit(self, df: pd.DataFrame, params: pd.DataFrame) -> pd.DataFrame:
        params.columns = ["constant", "discounts_params", "ads_params"]
        df_p = pd.merge(df, params, left_on="cat", right_index=True)
        df_p["pred"] = (
            df_p["constant"]
            + df_p["discounts"] * df_p["discounts_params"]
            + df_p["ads"] * df_p["ads_params"]
        )
        df_p.drop(["constant", "discounts_params", "ads_params"], axis=1, inplace=True)
        return df_p


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dataset", dest="input_dataset", required=True)
    parser.add_argument("--seed", dest="seed", default=755, type=int)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    random.seed(args.seed)

    with Run.get_context() as run:
        df = pd.read_csv(args.input_dataset)
        training_data = df[["cat", "discounts", "ads", "profit"]].copy(deep=True)
        model = PromotionModel(run=run)
        model.fit(training_data)
        logger.info("\nOptimal Promotion:\n%s", model.solution)
        lift = model.evaluate_promo()
        run.log(
            name="Model Lift",
            value=lift,
            description = "Lift of optimized promotion vs. no promotion",
        )
        model.save("outputs/model.joblib")
