import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator
from sklearn.model_selection import train_test_split

from src.fachprojekt.data_loader import load_data
import seaborn as sns


WEAR_NORM = mcolors.Normalize(vmin=0, vmax=27000)
CMAP = "viridis"
SPEED_GRID = np.arange(4000, 8001, 50)
WEAR_GRID = np.linspace(0, 27000, 10)
sns.set_theme(
    style="whitegrid",
    context="notebook",
    font_scale=1.1
)


def visualize_raw_data(df_a : pd.DataFrame, df_b : pd.DataFrame):

    fig1, ax1 = plt.subplots(figsize=(11,7))
    scatter_a = ax1.scatter(df_a["spindle_speed"],df_a["stability_limit"],c=df_a["wear"], cmap="viridis",vmin=0, vmax=27000)
    fig1.colorbar(scatter_a, ax=ax1, label="wear")

    mean_stability_limit_a = (
        df_a.groupby("spindle_speed")["stability_limit"].mean()
    )

    ax1.set_xlabel("Spindel speed")
    ax1.set_ylabel("depth of cut")
    ax1.set_title("DMU A")
    ax1.plot(
        mean_stability_limit_a.index,
        mean_stability_limit_a.values,
        color="red",
        label="Mean stability limit"
    )
    ax1.grid()
    ax1.legend()


    fig2, ax2 = plt.subplots(figsize=(11,7))
    scatter_b = ax2.scatter(df_b["spindle_speed"],df_b["stability_limit"],c=df_b["wear"],cmap="viridis",vmax=27000)    
    fig2.colorbar(scatter_b, ax=ax2, label="wear")

    mean_stability_limit_b = (
        df_b.groupby("spindle_speed")["stability_limit"].mean()
    )

    ax2.set_xlabel("Spindel speed")
    ax2.set_ylabel("depth of cut")
    ax2.set_title("DMU B")
 
    ax2.plot(
        mean_stability_limit_b.index,
        mean_stability_limit_b.values,
        color="red",
        label="Mean stability limit"
    )   
    ax2.grid()
    ax2.legend()

    plt.show()

def make_prediction_grid() -> pd.DataFrame:
    speed, wear = np.meshgrid(SPEED_GRID, WEAR_GRID)   # shape (10, 81)
    return pd.DataFrame({"spindle_speed": speed.ravel(), "wear": wear.ravel()})


def predict_on_grid(model, features: list[str]) -> np.ndarray:
    """Returns predictions with shape (10 wear values, 81 speeds)."""
    X = make_prediction_grid()[features]
    # models fitted on a DataFrame know their feature names, the RF was fitted on a numpy array
    if not hasattr(model, "feature_names_in_"):
        X = X.to_numpy()
    return model.predict(X).reshape(len(WEAR_GRID), len(SPEED_GRID))


def plot_model_predictions(ax, model, features: list[str], df: pd.DataFrame, title: str):
    """One curve per wear value (cf. Fig. 5 in Wiederkehr et al.) plus train/test trials."""
    predictions = predict_on_grid(model, features)
    cmap = plt.get_cmap(CMAP)
    for wear_value, curve in zip(WEAR_GRID, predictions):
        ax.plot(SPEED_GRID, curve, color=cmap(WEAR_NORM(wear_value)), linewidth=2)

    # same split as in models.py -> identical train/test trials for all three models
    df_train, df_test = train_test_split(df, test_size=0.2, random_state=42)
    ax.scatter(df_train["spindle_speed"], df_train["stability_limit"], c=df_train["wear"],
               cmap=CMAP, norm=WEAR_NORM, s=12, alpha=0.5, marker="o", label="Training data")
    ax.scatter(df_test["spindle_speed"], df_test["stability_limit"], c=df_test["wear"],
               cmap=CMAP, norm=WEAR_NORM, s=40, marker="^", edgecolors="black", linewidths=0.6,
               label="Test data")

    ax.set_title(title)
    ax.set_xlabel("Spindle speed n [1/min]")
    ax.set_xlim(SPEED_GRID[0], SPEED_GRID[-1])
    ax.set_ylim(0, 5)
    ax.yaxis.set_major_locator(MultipleLocator(0.5))   # labels every 0.5 mm
    ax.yaxis.set_minor_locator(MultipleLocator(0.1))   # 0.1 mm step
    ax.grid(which="minor", alpha=0.2)
    ax.legend(loc="lower right")


def plot_result_figures(models: list, df: pd.DataFrame, machine: str, save_path=None):
    """models: list of (model, features, title). One figure per machine, one panel per model."""
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 6), sharey=True,
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (bundle, features, title) in zip(axes, models):
        regressor = bundle["model"]
        plot_model_predictions(ax, regressor, features, df, title)
    axes[0].set_ylabel("Stability limit a_e,lim [mm]")

    sm = plt.cm.ScalarMappable(norm=WEAR_NORM, cmap=CMAP)
    fig.colorbar(sm, ax=axes, label="Wear s_w [mm²]", ticks=WEAR_GRID)
    fig.suptitle(f"Model predictions – {machine}")

    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    return fig



if __name__ == "__main__":
    df_a, df_b = load_data()
    visualize_raw_data(df_a,df_b)

