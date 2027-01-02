import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from src.fachprojekt.data_loader import load_data
from src.fachprojekt.transfer_learning import (
    FEATURES, TARGET, predict_correction, predict_target_only, train_source_model)
from src.fachprojekt.visualization import SPEED_GRID, WEAR_GRID, WEAR_NORM, make_prediction_grid


def draw(ax, prediction, title):
    curves = prediction.reshape(10, 81)
    for i in range(10):
        color = plt.cm.viridis(WEAR_NORM(WEAR_GRID[i]))
        ax.plot(SPEED_GRID, curves[i], color=color, label=f"wear {WEAR_GRID[i]:.0f}")
    ax.set_ylim(0, 5)
    ax.set_title(title)
    ax.set_xlabel("Spindle speed")
    ax.set_ylabel("Stability limit")


df_a, df_b = load_data()
pool, test = train_test_split(df_b, test_size=0.2, random_state=42)
source_model = train_source_model(df_a)

X_grid = make_prediction_grid()[FEATURES].to_numpy()


def plot_images(order, name):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for row, k in enumerate([10, 200]):
        chosen = order.head(k)
        X_target = chosen[FEATURES].to_numpy()
        y_target = chosen[TARGET].to_numpy()
        draw(axes[row, 0], predict_target_only(X_target, y_target, X_grid), f"Target only, k = {k}")
        draw(axes[row, 1], predict_correction(source_model, X_target, y_target, X_grid), f"Correction, k = {k}")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{name} selection")
    fig.tight_layout()
    fig.savefig(f"results/figures/prediction_images_{name}.png", dpi=150)


random_order = pool.sample(frac=1, random_state=0)
chronological_order = pool.sort_index()

plot_images(random_order, "random")
plot_images(chronological_order, "chronological")
plt.show()