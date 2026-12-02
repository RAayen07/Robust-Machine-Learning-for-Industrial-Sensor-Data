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

sns.set_theme(
    style="whitegrid",
    context="notebook",
    font_scale=1.1
)


def visualize_raw_data(df_a : pd.DataFrame, df_b : pd.DataFrame):

    fig1, ax1 = plt.subplots(figsize=(11,7))
    scatter_a = ax1.scatter(df_a["spindle_speed"],df_a["stability_limit"],c=df_a["wear"], cmap="viridis", vmax=27000)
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
    scatter_b = ax2.scatter(df_b["spindle_speed"],df_b["stability_limit"],c=df_b["wear"], cmap="viridis", vmax=27000)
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



if __name__ == "__main__":
    df_a, df_b = load_data()
    visualize_raw_data(df_a,df_b)