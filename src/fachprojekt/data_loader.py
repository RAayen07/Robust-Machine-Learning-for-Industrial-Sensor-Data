import numpy as np
import pandas as pd

def load_data()->list[pd.DataFrame]: 
    dmu_a_data = np.load(r"data\raw\DMU_A.npz")
    dmu_b_data = np.load(r"data\raw\DMU_B.npz")

    print(dmu_a_data.files)
    print(dmu_b_data.files)

    spindle_speed_a = dmu_a_data["spindle_speed"]
    spindle_speed_b = dmu_b_data["spindle_speed"]

    print("spindle_speed_a : ")
    print(spindle_speed_a[:5])
    print("spindle_speed_b : ")
    print(spindle_speed_b[:5])

    print(f"shape of spindle_speed_a :{np.shape(spindle_speed_a)}")
    print(f"Number of Elements in spindle_speed_a :{len(spindle_speed_a)}")

    print(f"shape of spindle_speed_b :{np.shape(spindle_speed_b)}")
    print(f"Number of Elements in spindle_speed_b :{len(spindle_speed_b)}")

    
    wear_a = dmu_a_data["wear"]
    wear_b = dmu_b_data["wear"]

    print("waer_a : ")
    print(wear_a[:5])
    
    print("waer_b : ")
    print(wear_b[:5])


    print(f"shape of wear_a :{np.shape(wear_a)}")
    print(f"Number of Elements in wear_a :{len(wear_a)}")

    print(f"shape of wear_b :{np.shape(wear_b)}")
    print(f"Number of Elements in wear_b :{len(wear_b)}")


    stability_limit_a = dmu_a_data["stability_limit"] 
    stability_limit_b = dmu_b_data["stability_limit"]

    print("stability_limit_a : ")
    print(stability_limit_a[:5])
    print("stability_limit_b : ")
    print(stability_limit_b[:5])

    print(f"shape of stability_limit_a :{np.shape(stability_limit_a)}")
    print(f"Number of Elements in stability_limit_a :{len(stability_limit_a)}")

    print(f"shape of stability_limit_b :{np.shape(stability_limit_b)}")
    print(f"Number of Elements in stability_limit_b :{len(stability_limit_b)}")

    # array_a = np.array([spindle_speed_a,wear_a,stability_limit_a])
    # array_b = np.array([spindle_speed_b,wear_b,stability_limit_b])

    # df_a = pd.Dataframe(array_a.T)
    # df_b = pd.Dataframe(array_b.T)

    df_a = pd.DataFrame({
        "spindle_speed": spindle_speed_a,
        "wear": wear_a,
        "stability_limit": stability_limit_a
    })

    df_b = pd.DataFrame({
        "spindle_speed": spindle_speed_b,
        "wear": wear_b,
        "stability_limit": stability_limit_b
    })

    print("table A : ")
    print(df_a.head(5))

    print("table B : ")
    print(df_b.head(5))

    print(">>>>>>>>>>>>>>>>")

    print(df_a.info())
    print("################")
    print(df_b.info())

    print(df_a.describe())
    print("################")
    print(df_b.describe())

    return df_a, df_b

if __name__ == "__main__":
    load_data()