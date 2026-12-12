import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer 
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor 

MODEL_FILE="model.pkl"
PIPELINE_FILE="pipeline.pkl"
# print("Current directory:", os.getcwd())
# print("Model exists:", os.path.exists(MODEL_FILE))
# print("Pipeline exists:", os.path.exists(PIPELINE_FILE))


def build_pipeline(nums,cat):
    nums_pipeline=Pipeline([
        ("impute",SimpleImputer(strategy="median")),
        ("scaler",StandardScaler())
    ])

    cat_pipeline=Pipeline([
        ("encoding",OneHotEncoder(handle_unknown="ignore"))
    ])

    full_pipeline=ColumnTransformer([
        ("num",nums_pipeline,nums),
        ("cat",cat_pipeline,cat)
    ])
    return full_pipeline



if not os.path.exists(MODEL_FILE):
   
    df=pd.read_csv("housing.csv")
    # print(df.head())
    df["Income_cat"]=pd.cut(df["median_income"],bins=[0,1.5,3.0,4.5,6.0,np.inf],labels=[1,2,3,4,5])
    split=StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)
    for train,test in split.split(df,df["Income_cat"]):
        # strat_train=train it returns the row numbers
        strat_train=df.loc[train].drop("Income_cat",axis=1)
        strat_test=df.loc[test].drop("Income_cat",axis=1).to_csv("input.csv",index=False)
    # print(strat_train.head())
    housing=strat_train.copy()

    housing_labels=housing["median_house_value"]
    housing_features=housing.drop("median_house_value",axis=1)
    # print(housing.head())
    # print(housing_labels.head())

    nums_housing=housing_features.drop("ocean_proximity",axis=1).columns
    # print(nums_housing)
    cat_housing=["ocean_proximity"]

    pipeline=build_pipeline(nums_housing,cat_housing)
    housing_final=pipeline.fit_transform(housing_features)
    # print(housing_final)
    model=RandomForestRegressor()
    model.fit(housing_final,housing_labels)
    joblib.dump(model,MODEL_FILE)
    joblib.dump(pipeline,PIPELINE_FILE)
    print("Model and pipeline pickle file is created")
else:
    model=joblib.load(MODEL_FILE)
    pipeline=joblib.load(PIPELINE_FILE)
    # print(pipeline)
    input_data=pd.read_csv("input.csv")
    # print(input_data)
    transform_input=pipeline.transform(input_data)
    # print(transform_input)
    predictions=model.predict(transform_input)
    # print(predictions)
    input_data["median_house_value"] = predictions
    # print(input_data.head())
    input_data.to_csv("output.csv",index=False)
    print("Complete")
    





