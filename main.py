from pathlib import Path

import matplotlib.pyplot as plt

from src.fachprojekt.data_loader import load_data
from src.fachprojekt.models import linear_regression_sklearn, Random_forest_regressor_sklearn
from src.fachprojekt.visualization import plot_result_figures
from src.fachprojekt.evaluation import evaluate_lr_rf

FIGURES_DIR = Path("results/figures")
TABLES_DIR = Path("results/tables")

def main():
    df_a, df_b = load_data()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    for machine, df in [("DMU_A", df_a), ("DMU_B", df_b)]:
        lr_speed,X_lr_train, X_lr_test,Y_lr_train, Y_lr_test = linear_regression_sklearn(df, ["spindle_speed"])
        lr_speed_wear,  X_lrs_train,X_lrs_test ,Y_lrs_train, Y_lrs_test = linear_regression_sklearn(df, ["spindle_speed", "wear"])
        rf,X_rf_train, X_rf_test,Y_rf_train,Y_rf_test = Random_forest_regressor_sklearn(df)

        lr={"model":lr_speed,
            "data":[X_lr_train, X_lr_test, Y_lr_train, Y_lr_test]}
        lrs= {"model":lr_speed_wear,
            "data":[X_lrs_train, X_lrs_test,Y_lrs_train, Y_lrs_test]}
        rf= {"model":rf,
            "data":[X_rf_train, X_rf_test, Y_rf_train, Y_rf_test]}
        models=[
            (lr, ["spindle_speed"], "Linear model (speed)"),
            (lrs, ["spindle_speed", "wear"], "Linear model (speed + wear)"),
            (rf, ["spindle_speed", "wear"], "Random forest (speed + wear)"),]
        
        plot_result_figures(models, df, machine, FIGURES_DIR / f"predictions_{machine}.png")
        print(f"Evaluation {machine} (test set)")
        results = evaluate_lr_rf(models)
        results.to_csv(TABLES_DIR / f"metrics_{machine}.csv", index=False, float_format="%.4f")

    plt.show()


if __name__ == "__main__":
    main()
