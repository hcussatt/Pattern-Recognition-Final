import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

#training set

train_df = pd.read_csv("train.csv")
drop_vars = ["id","contact","month","day_of_week",]
train_df.drop(drop_vars, axis=1, inplace=True)
train_df.info()

train_df["job"] = train_df["job"].replace({"admin." : 0,"blue-collar" : 1,"entrepreneur": 2,"housemaid": 3,"management": 4,"retired": 5,"self-employed": 6,"services": 7,"student": 8,"technician": 9,"unemployed": 10,"unknown": 100})
train_df["marital"] = train_df["marital"].replace({"divorced": 0,"married":1,"single":2,"unknown":100})
train_df["education"] = train_df["education"].replace({"basic.4y":0,"basic.6y":1,"basic.9y":2,"high.school":3,"illiterate":4,"professional.course":5,"university.degree":6,"unknown":100})
train_df["default"] = train_df["default"].replace({"no":0,"yes":1,"unknown":100})
train_df["housing"] = train_df["housing"].replace({"no":0,"yes":1,"unknown":100})
train_df["loan"] = train_df["loan"].replace({"no":0,"yes":1,"unknown":100})
train_df["poutcome"] = train_df["poutcome"].replace({"failure":0,"nonexistent":1,"success":2})
train_df["y"] = train_df["y"].replace({"yes":0, "no":1})


imputer = IterativeImputer(estimator=RandomForestRegressor(), missing_values=100)
features = ["job", "marital", "education", "default", "housing", "loan"]  # Ensure all features are numerical
train_df[features] = imputer.fit_transform(train_df[features])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(train_df)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
dbscan = DBSCAN(eps=0.5, min_samples=5)
clusters = dbscan.fit_predict(X_pca)

outliers = np.sum(clusters == -1)
train_df['outlier'] = np.where(clusters == -1, -1, 1)


#testing set

# test_df = pd.read_csv("train.csv")
# drop_vars = ["id","contact","month","day_of_week",]
# test_df.drop(drop_vars, axis=1, inplace=True)
# test_df.info()

# test_df["job"] = test_df["job"].replace({"admin." : 0,"blue-collar" : 1,"entrepreneur": 2,"housemaid": 3,"management": 4,"retired": 5,"self-employed": 6,"services": 7,"student": 8,"technician": 9,"unemployed": 10,"unknown": 100})
# test_df["marital"] = test_df["marital"].replace({"divorced": 0,"married":1,"single":2,"unknown":100})
# test_df["education"] = test_df["education"].replace({"basic.4y":0,"basic.6y":1,"basic.9y":2,"high.school":3,"illiterate":4,"professional.course":5,"university.degree":6,"unknown":100})
# test_df["default"] = test_df["default"].replace({"no":0,"yes":1,"unknown":100})
# test_df["housing"] = test_df["housing"].replace({"no":0,"yes":1,"unknown":100})
# test_df["loan"] = test_df["loan"].replace({"no":0,"yes":1,"unknown":100})
# test_df["poutcome"] = test_df["poutcome"].replace({"failure":0,"nonexistent":1,"success":2})
# test_df["y"] = test_df["y"].replace({"yes":0, "no":1})


# imputer = IterativeImputer(estimator=RandomForestRegressor(), missing_values=100)
# features = ["job", "marital", "education", "default", "housing", "loan"]  # Ensure all features are numerical
# test_df[features] = imputer.fit_transform(test_df[features])

# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(test_df)

# pca = PCA(n_components=2)
# X_pca = pca.fit_transform(X_scaled)
# dbscan = DBSCAN(eps=0.5, min_samples=5)
# clusters = dbscan.fit_predict(X_pca)

# outliers = np.sum(clusters == -1)
# test_df['outlier'] = np.where(clusters == -1, -1, 1)



#training 
shuffle = True
test_size_ratio = 0.25
random_state = 100
train_df, test_df = train_test_split(train_df, test_size=test_size_ratio, random_state=random_state, shuffle=shuffle)
print(train_df.shape, test_df.shape)

target = "y"

X_train = train_df.drop(target, axis=1).values
y_train = train_df[target].values

X_test = test_df.drop(target, axis=1).values
y_test = test_df[target].values


# Normalize the data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = MLPClassifier(hidden_layer_sizes=(50, 30),
                      max_iter=300,
                      activation='relu',
                      solver='adam',
                      batch_size=200,
                      learning_rate='invscaling',
                      learning_rate_init=0.01,
                      power_t=0.5,  # Exponent for inverse scaling learning rate
                      warm_start=True,
                      random_state=100,
                      verbose=True) # Enable verbose to monitor

# Fit the model
model.fit(X_train, y_train)

# Access the loss_curve_ attribute
loss_values = model.loss_curve_
y_prob = model.predict_proba(X_test)
print("Estimated probs:", y_prob[:10])

y_cls = model.predict(X_test)
print("Estimated classes:", y_cls[:10])
print()
print("Accuracy:", accuracy_score(y_test, y_cls))
print("F1:", f1_score(y_test, y_cls))
print("ROC AUC:", roc_auc_score(y_test, y_prob[:, 1]))
conf_matrix = confusion_matrix(y_test, y_cls)
conf_matrix_df = pd.DataFrame(
    conf_matrix,
    columns=["Predicted Not-Subscribed", "Predicted Not-Subscribed"],
    index=["Actual Not-Subscribed", "Actual Not-Subscribed"]
)
print(conf_matrix_df)