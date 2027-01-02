from src.fachprojekt.data_loader import load_data
from src.fachprojekt.models import Random_forest_regressor_sklearn
from src.fachprojekt.evaluation import score
BUDGETS = [10, 25, 50, 100, 200]

RANDOM_SEEDS = range(20)

CHRONOLOGICAL_TOOLS = range(1, 4)

def evaluate_reference_model(df_b):

    model, X_train, X_test, y_train, y_test = \
        Random_forest_regressor_sklearn(df_b)

    y_pred = model.predict(X_test)

    metrics = score(y_test, y_pred)

    return metrics

def run_experiments():
    df_a, df_b = load_data()

    reference_metrics = evaluate_reference_model(df_b)
    
    # Zufällige Auswahl
    for seed in RANDOM_SEEDS:

        for k in BUDGETS:

            print(f"Random | Seed: {seed} | Budget: {k}")

    # Chronologische Auswahl
    for tool in CHRONOLOGICAL_TOOLS:

        for k in BUDGETS:

            print(f"Chronological | Tool: {tool} | Budget: {k}")


if __name__ == "__main__":
    run_experiments()