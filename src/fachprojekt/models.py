import numpy as np 
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

MAX_ITERATIONS = 100000

def linear_regression_sklearn(df: pd.DataFrame, features : list[str]) :
    
    print(f"Features : {features}")
    spindle_speed = df[features] # X waer, if we use linear regression with 2 features  
    stability_limit = df["stability_limit"]


    spindle_speed_train, spindle_speed_test, stability_limit_train, stability_limit_test = train_test_split(spindle_speed,
                                                                                                            stability_limit,
                                                                                                            test_size=0.2,
                                                                                                            random_state=42
                                                                                                            )

    # model_a : y = wx + b   
    print("____model____")
    model = LinearRegression().fit(spindle_speed_train,stability_limit_train)
    print(f"w = {model.coef_}")
    print(f"b = {model.intercept_}")


    return model,spindle_speed_train,spindle_speed_test, stability_limit_train, stability_limit_test

def Random_forest_regressor_sklearn(df : pd.DataFrame) :

    spindle_speed_X_wear = df[["spindle_speed", "wear"]].to_numpy()
    stability_limit = np.array(df["stability_limit"])

    X_train, X_test, Y_train, Y_test = train_test_split(spindle_speed_X_wear,stability_limit,test_size=0.2, random_state=42)
    regressor = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        oob_score=True #OUT_OF_BAG SAMPLES 
    )
    regressor.fit(X_train,Y_train)
    
    return regressor,X_train,X_test,Y_train,Y_test

# def linear_regression_scratch_one_feature(df: pd.DataFrame):

#     # feature scaling
#     spindle_speed = np.array(df["spindle_speed"]) / 1000 
#     stability_limit = np.array(df["stability_limit"])

#     X_train, X_test, Y_train, Y_test = train_test_split(spindle_speed,stability_limit,test_size=0.2, random_state=42)

#     w = 0.0
#     b = 3.5

#     model = w * X_train + b

#     n = len(X_train)
#     diff = model - Y_train
#     # cost_function = (1/(2*n)) * np.sum(diff**2)

#     learning_rate = 0.01
#     tolerance = 0.00001
    

#     w_diff = 9999999999999
#     b_diff = 9999999999999
#     iteration = 0
#     #Gradient decent algorithm
#     while((w_diff > tolerance or b_diff > tolerance) and iteration<MAX_ITERATIONS ) :
#         # w = w - alpha * partial_derivative_of_cost_function
#         w_temp = w - ( learning_rate * (1/n) * np.sum(X_train * diff) ) 
#         # b = b - alpha * partial_derivative_of_cost_function
#         b_temp = b - ( learning_rate * (1/n) * np.sum(diff) ) 

#         w_diff = abs(w - w_temp)
#         b_diff = abs(b - b_temp)

#         w = w_temp
#         b = b_temp

#         model = w * X_train + b
#         diff = model - Y_train

#         iteration+=1

#     print(f"model : {w}X + {b}")

# def linear_regression_scratch_two_features(df: pd.DataFrame):

#     # feature scaling
#     spindle_speed_X_wear = df[["spindle_speed", "wear"]].to_numpy()
#     # spindle_speed_X_wear[:, 0] /= 1000
#     # spindle_speed_X_wear[:, 1] /= 10000
#     X = df[["spindle_speed", "wear"]].to_numpy(dtype=float) / [1000, 10000]
    
#     stability_limit = np.array(df["stability_limit"])

#     X_train, X_test, Y_train, Y_test = train_test_split(spindle_speed_X_wear,stability_limit,test_size=0.2, random_state=42)

#     w1 = 0.0
#     w2 = 2.0
#     b = 3.5

#     model = w1 * X_train[:, 0] + w2 * X_train[:, 1] + b 

#     n = len(X_train)
#     diff = model - Y_train
#     # cost_function = (1/(2*n)) * np.sum(diff**2)

#     learning_rate = 0.01
#     tolerance = 0.00001
    

#     w1_diff = 9999999999999
#     w2_diff = 9999999999999
#     b_diff = 9999999999999

#     iteration = 0
#     #Gradient decent algorithm
#     while((w1_diff > tolerance or w2_diff > tolerance or b_diff > tolerance) and iteration<MAX_ITERATIONS ) :
#         # w1 = w1 - alpha * partial_derivative_of_cost_function
#         w1_temp = w1 - ( learning_rate * (1/n) * np.sum(X_train[:, 0] * diff) ) 
#         # w2 = w2 - alpha * partial_derivative_of_cost_function
#         w2_temp = w2 - ( learning_rate * (1/n) * np.sum(X_train[:, 1] * diff) ) 
#         # b = b - alpha * partial_derivative_of_cost_function

#         b_temp = b - ( learning_rate * (1/n) * np.sum(diff) ) 

#         w1_diff = abs(w1 - w1_temp)
#         w2_diff = abs(w2 - w2_temp)
#         b_diff = abs(b - b_temp)
        
#         w1 = w1_temp
#         w2 = w2_temp
#         b = b_temp
        
#         model = w1 * X_train[:, 0] + w2 * X_train[:, 1] + b
#         diff = model - Y_train

#         iteration+=1

#     print(f"model : {w1}X1 + {w2}X2 + {b}")
