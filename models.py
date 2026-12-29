from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from config import config
from pipeline import run_experiment


MODELS = {
    'LogisticRegression': LogisticRegression,
    'KNeighborsClassifier': KNeighborsClassifier,
    'RandomForestClassifier': RandomForestClassifier,
    'CatBoostClassifier': CatBoostClassifier,
    'LightGBMClassifier': LGBMClassifier,
    'XGBoostClassifier': XGBClassifier,
    'DecisionTreeClassifier': DecisionTreeClassifier,
}


def run(model_name):
    model_class = MODELS[model_name]
    fixed_params = config.models[model_name].fixed_params

    def train_model(preprocessor, X_train, y_train, X_eval, params):
        model = model_class(**fixed_params, **params)
        pipeline = Pipeline([('preprocessor', preprocessor), ('model', model)])
        pipeline.fit(X_train, y_train)
        return pipeline, pipeline.predict(X_eval)

    return run_experiment(model_name, train_model)
