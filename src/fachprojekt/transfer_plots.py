from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from src.fachprojekt.data_loader import load_data
from src.fachprojekt.transfer_learning import FEATURES, TARGET, predict_target_only
from src.fachprojekt.visualization import SPEED_GRID, WEAR_GRID, WEAR_NORM, make_prediction_grid

df_a, df_b = load_data()
pool, test = train_test_split(df_b, test_size=0.2, random_state=42)

order = pool.sample(frac=1, random_state=0)
chosen = order.head(10)

grid = make_prediction_grid()
prediction = predict_target_only(
    chosen[FEATURES].to_numpy(),
    chosen[TARGET].to_numpy(),
    grid[FEATURES].to_numpy(),
)
print(chosen)
print(prediction.shape)
curves = prediction.reshape(10, 81)
print(curves.shape)
for i in range(10):
    color = plt.cm.viridis(WEAR_NORM(WEAR_GRID[i]))
    plt.plot(SPEED_GRID, curves[i], color=color, label=f"wear {WEAR_GRID[i]:.0f}")
plt.ylim(0, 5)
plt.legend()
plt.xlabel("Spindle speed")
plt.ylabel("Stability limit")
plt.show()