from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
import pandas as pd
import numpy as np

# load
df=pd.read_csv("housing.csv")
# split
df["income_cat"]=pd.cut(df["median_income"],bins=[0,1.5,3.0,4.5,6.0,np.inf],labels=[1,2,3,4,5])
split=StratifiedShuffleSplit(n_splits=2,test_size=0.2,random_state=42)
for train_index,test_index in split.split(df,df["income_cat"]):
    start_train=df.loc[train_index].drop("income_cat",axis=1)
    start_test=df.loc[test_index].drop("income_cat",axis=1)

housing=start_train.copy()

housing_labels=housing["median_house_value"]
housing=housing.drop("median_house_value",axis=1)

# print(housing,housing_labels)

num_att=housing.drop("ocean_proximity",axis=1).columns.tolist()
# print(num_att)
cat_att=["ocean_proximity"]

# for numerical
num_pipeline=Pipeline([
    ("imputer",SimpleImputer(strategy="median")),
    ("Scaler",StandardScaler())
])

cat_pipeline=Pipeline([
    ("OneHotEncoder",OneHotEncoder(handle_unknown="ignore")),
    
])

# full Pipeline
full_pipeline=ColumnTransformer([
    ("num",num_pipeline,num_att),
    ("cat",cat_pipeline,cat_att),
])

housing_final=full_pipeline.fit_transform(housing)
print(housing_final)
