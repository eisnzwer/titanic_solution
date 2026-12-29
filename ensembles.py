import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline

from config import config
from models import MODELS
from pipeline import make_cv, run_experiment


def train_base_models(preprocessor, X_train, y_train):
    models = []
    for name in config.ensemble_models:
        classifier = MODELS[name](**config.models[name].fixed_params)
        model = make_pipeline(clone(preprocessor), classifier)
        model.fit(X_train, y_train)
        models.append(model)
    return models


def train_meta_model(model_name, models, X_train, y_train):
    train_probabilities = []
    for model in models:
        probabilities = cross_val_predict(
            model, X_train, y_train, cv=make_cv(), method='predict_proba'
        )
        train_probabilities.append(probabilities[:, 1])

    meta_model = Ridge() if model_name == 'StackingRidge' else LinearRegression()
    meta_model.fit(np.column_stack(train_probabilities), y_train)
    return meta_model


def run(model_name):
    def train_ensemble(preprocessor, X_train, y_train, X_eval, _params):
        models = train_base_models(preprocessor, X_train, y_train)

        if model_name == 'Voting':
            votes = [model.predict(X_eval) for model in models]
            majority = np.mean(votes, axis=0) > 0.5
            return models, majority.astype(int)

        probabilities = [model.predict_proba(X_eval)[:, 1] for model in models]
        if model_name == 'Averaging':
            average = np.mean(probabilities, axis=0)
            return models, (average >= 0.5).astype(int)

        meta_model = train_meta_model(model_name, models, X_train, y_train)
        scores = meta_model.predict(np.column_stack(probabilities))
        return (models, meta_model), (scores >= 0.5).astype(int)

    return run_experiment(model_name, train_ensemble, use_optuna=False)
