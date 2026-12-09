from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

# load
df=pd.read_csv("housing.csv")
# split
df["income_cat"]=pd.cut(df["median_income"],bins=[0,1.5,3.0,4.5,6.0,np.inf],labels=[1,2,3,4,5])
split=StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)
for train_index,test_index in split.split(df,df["income_cat"]):
    start_train=df.loc[train_index].drop("income_cat",axis=1)
    start_test=df.loc[test_index].drop("income_cat",axis=1)

housing=start_train.copy()

housing_labels=housing["median_house_value"]
housing=housing.drop("median_house_value",axis=1)
# print(housing)
# print(housing_labels)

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
# print(housing_final)


# # linear Regression 
# lin_reg=LinearRegression()
# lin_reg.fit(housing_final,housing_labels)
# lin_pre=lin_reg.predict(housing_final)
# # print(lin_pre[:5])
# lin_rmse=root_mean_squared_error(housing_labels,lin_pre)
# print(f"The root mean square error from linear regression model {lin_rmse}")


# linear Regression cross validation
lin_reg=LinearRegression()
# lin_reg.fit(housing_final,housing_labels)
# lin_pre=lin_reg.predict(housing_final)
# print(lin_pre[:5])
lin_rmse=-cross_val_score(lin_reg,housing_final,housing_labels,scoring="neg_root_mean_squared_error",cv=10)
# print(f"The root mean square error from linear regression model {lin_rmse}")
print("The mean of the linear regression is ",lin_rmse.mean())
# print(pd.Series(lin_rmse).describe())



# DecisionTreeRegressor
# DecisionTree_reg=DecisionTreeRegressor()
# DecisionTree_reg.fit(housing_final,housing_labels)
# DecisionTree_pre=DecisionTree_reg.predict(housing_final)
# print(DecisionTree_pre[:5])
# DecisionTree_rmse=root_mean_squared_error(housing_labels,DecisionTree_pre)
# print(f"The root mean square error from decisiontree regression model {DecisionTree_rmse}")

# cross validation on decision tree
DecisionTree_reg=DecisionTreeRegressor()
# DecisionTree_reg.fit(housing_final,housing_labels)
# DecisionTree_pre=DecisionTree_reg.predict(housing_final)
# print(DecisionTree_pre[:5])
DecisionTree_rmse=-cross_val_score(DecisionTree_reg,housing_final,housing_labels,scoring="neg_root_mean_squared_error",cv=10)
# print(f"The root mean square error from decisiontree regression model {DecisionTree_rmse}")
print("Average RMSE of decision tree regression:", DecisionTree_rmse.mean())
# print(pd.Series(DecisionTree_rmse).describe())



# RandomForestRegressor
# RandonForest_reg=RandomForestRegressor()
# RandonForest_reg.fit(housing_final,housing_labels)
# RandonForest_pre=RandonForest_reg.predict(housing_final)
# # print(RandonForest_pre[:5])
# RandonForest_rmse=root_mean_squared_error(housing_labels,RandonForest_pre)
# print(f"The root mean square error from RandonForest regression model {RandonForest_rmse}")

# RandomForestRegressor cross validation
RandonForest_reg=RandomForestRegressor()
# RandonForest_reg.fit(housing_final,housing_labels)
# RandonForest_pre=RandonForest_reg.predict(housing_final)
# print(RandonForest_pre[:5])
RandonForest_rmse=-cross_val_score(RandonForest_reg,housing_final,housing_labels,scoring="neg_root_mean_squared_error",cv=10)
# print(f"The root mean square error from RandonForest regression model {RandonForest_rmse}")
print("the mean of random forest regressor is ",RandonForest_rmse.mean())
# print(pd.Series(RandonForest_rmse).describe())

