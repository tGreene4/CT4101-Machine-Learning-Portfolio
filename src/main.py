from ucimlrepo import fetch_ucirepo 
import pandas
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split,RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score, make_scorer, accuracy_score
from sklearn.compose import ColumnTransformer,make_column_selector
from scipy.stats import randint
  
# fetch dataset 
mushroom = fetch_ucirepo(id=73)
dataset = mushroom.data
feature_list = dataset.features.columns.tolist()

#data audit
print(mushroom.metadata,"\n", mushroom.variables, f"Features: {feature_list}\n", f"Data Shape: {dataset.features.shape}\n", f"Model Target: {dataset.targets.columns.tolist()}\n")
print(pandas.concat((dataset.features,dataset.targets),axis=1))
print(f"Missing stalk-root values:\n{dataset.features.isna().sum().to_string()}")
print(f"Duplicate values: {int(dataset.features.duplicated().sum())}")
for feature in dataset.features:
    print(dataset.features[feature].value_counts().to_string(),"\n")
print(dataset.targets["poisonous"].value_counts().to_string())

#preprocessing
x = dataset.features
y = dataset.targets["poisonous"]
x_train,x_test,y_train,y_test = train_test_split(x,y,random_state=64,test_size=.25)
encoder = OrdinalEncoder()
imputer = SimpleImputer(strategy="constant",fill_value="g")
pipeline = make_pipeline(ColumnTransformer([("impute_stalk_root",imputer,make_column_selector(pattern="stalk-root"))],remainder = "passthrough"),encoder)

#baseline
baseline_pipeline = clone(pipeline)
baseline_pipeline.steps.append(("classifier",RandomForestClassifier(random_state=42,max_features=22,n_jobs=-1)))
baseline_pipeline.fit(x_train,y_train)

def custom_scorer(y,y_pred):
    return abs(0.7 - accuracy_score(y=='e',y_pred=='e'))

np.random.seed(seed = 11)
cv_search = RandomizedSearchCV(baseline_pipeline,random_state=26,param_distributions=
                               {'classifier__n_estimators': randint(2,20),
                                'classifier__max_depth': randint(3, 15),
                                'classifier__min_samples_split': randint(2, 10),
                                'classifier__min_samples_leaf': randint(1, 5)},
                                scoring= make_scorer(custom_scorer),
                                n_jobs=-1,
                                n_iter=30,
                                cv=5)
cv_search.fit(x_train,y_train)

print("\nValidated hyperparameters: ",cv_search.best_params_)

#feature pool culled models
feature_pool_culled = []
for i in range(22):
    new_pipeline = clone(pipeline)
    new_pipeline.steps.append(("classifier",RandomForestClassifier(random_state=42,max_features=22-i,n_jobs=-1)))
    new_pipeline.set_params(**cv_search.best_params_)
    feature_pool_culled.append(new_pipeline)

#feature culled models
specific_feature_removed = {}
for rm_feature in feature_list:
    culled_list = feature_list.copy()
    culled_list.remove(rm_feature)
    train_subset = x_train[culled_list]
    specific_feature_removed[rm_feature] = train_subset

#baseline evaluation
print("\nBaseline: ")
print(f"Accuracy: {baseline_pipeline.score(x_test,y_test)}")
test_predict = baseline_pipeline.predict(x_test)
print(f"Average Precision Score: {average_precision_score(y_test=='e',test_predict=='e')}")
print(f"F1 Score: {f1_score(y_test=='e',test_predict=='e')}")
importances = baseline_pipeline.named_steps["classifier"].feature_importances_

#specific feature cull evaluation
specific_feature_result = {}
feature_cull_pipeline = clone(baseline_pipeline)
feature_cull_pipeline.set_params(**cv_search.best_params_)
for feature in feature_list:
    feature_cull_pipeline.fit(specific_feature_removed[feature],y_train)
    test_predict = feature_cull_pipeline.predict(x_test)
    result = (feature_cull_pipeline.score(x_test,y_test),
              average_precision_score(y_test=='e',test_predict=='e'),
              f1_score(y_test=='e',test_predict=='e')
    )
    specific_feature_result[feature] = result

#feature pool cull evaluation
feature_pool_result = []
for model in feature_pool_culled:
    model.fit(x_train,y_train)
    model.predict(x_test)
    result = (model.score(x_test,y_test),
                  average_precision_score(y_test=='e',test_predict=='e'),
                  f1_score(y_test=='e',test_predict=='e')
        )
    feature_pool_result.append(result)
    
#result summary
bar_range = np.arange(0,len(importances))
fig1 = plt.bar(bar_range,height = importances,width = .6)
xticks = plt.xticks(bar_range,feature_list,rotation=45)
plt.title("Feature Importance")
plt.show()

fig2, (ax1,ax2,ax3) = plt.subplots(1,3,figsize=(18,6))
ax2.set_axis_off()
feature_cull_bar = ax1.grouped_bar(specific_feature_result,tick_labels=["Accuracy","Average Precision Score","F1 Score"],group_spacing=2)
group_cull_bar = ax3.grouped_bar(feature_pool_result,tick_labels=["Accuracy","Average Precision Score","F1 Score"],group_spacing=2)
ax1.set_title("Specific Feature Culling")
ax1.legend(bbox_to_anchor=(1, 1),loc=2)
ax3.legend(labels=range(22,0,-1),bbox_to_anchor=(1, 1),loc = 2)
ax3.set_title("Candidate Feature Pool Culling")
plt.title("Feature/Feature Pool Culling")
plt.show()

#importance vs. precision effect of specific feature culling
precisions = list(res[1] for res in specific_feature_result.values())
print(specific_feature_result)
plt.scatter(precisions,importances)
plt.xlabel("Precision Score")
plt.ylabel("Feature Importance")
plt.title("Feature Importance vs. Average Precision")
plt.legend(feature_list,bbox_to_anchor=(1, 1),loc=2)
plt.show()

