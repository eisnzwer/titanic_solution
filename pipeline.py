import numpy as np
import optuna
import pandas as pd
from sklearn import metrics
from sklearn.model_selection import StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from config import PROJECT_ROOT, config
from tuning import suggest_params


def extract_title(names):
    titles = names.str.split(', ').str[1].str.split('.').str[0]
    return titles.where(titles.isin(['Mr', 'Miss', 'Mrs', 'Master']), 'Other')


def build_preprocessor(scaling):
    options = config.preprocessing
    encoders = {
        'onehot': OneHotEncoder(handle_unknown='ignore', sparse_output=False),
        'ordinal': OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1),
    }

    numerical = SimpleImputer(strategy=options.numerical_imputation)

    categorical = Pipeline([
        ('imputer', SimpleImputer(strategy=options.categorical_imputation)),
        ('encoder', encoders[options.encoding]),
    ])

    preprocessor = ColumnTransformer([
        ('numerical', numerical, list(config.features.numerical)),
        ('categorical', categorical, list(config.features.categorical)),
    ])

    return Pipeline([
        ('preprocessor', preprocessor),
        ('scaler', StandardScaler() if scaling else 'passthrough'),
    ])


def make_cv():
    return StratifiedKFold(
        n_splits=config.split.n_splits,
        shuffle=config.split.shuffle,
        random_state=config.split.random_state if config.split.shuffle else None,
    )


def run_experiment(model_name, train_model, use_optuna=True):
    train_data = pd.read_csv(PROJECT_ROOT / config.paths.train)
    test_data = pd.read_csv(PROJECT_ROOT / config.paths.test)

    for data in (train_data, test_data):
        data['Title'] = extract_title(data['Name'])
        data['Deck'] = data['Cabin'].str[0].fillna('Unknown')
        data['FamilySize'] = data['SibSp'] + data['Parch'] + 1

    features = list(config.features.numerical) + list(config.features.categorical)

    X = train_data[features]
    y = train_data[config.features.target]
    X_test = test_data[features]

    model_config = config.models[model_name]
    n_trials = config.optuna.n_trials
    scaling = model_config.get('scaling', config.preprocessing.scaling)
    metric = getattr(metrics, f'{config.metric.name}_score')
    cv = make_cv()

    if config.logging.prints:
        print(f'Selected model: {model_name}')
        print(f'Features: {features}')
        print(f'Encoding: {config.preprocessing.encoding}')
        print(f'Scaling: {scaling}')
        print(f'Folds: {config.split.n_splits}')
        if use_optuna:
            print(f'Optuna trials: {n_trials}')

    def fit_predict(X_train, y_train, X_eval, params):
        preprocessor = build_preprocessor(scaling)
        return train_model(preprocessor, X_train, y_train, X_eval, params)

    def evaluate(params):
        scores = []
        for train_idx, valid_idx in cv.split(X, y):
            _, predictions = fit_predict(
                X.iloc[train_idx], y.iloc[train_idx], X.iloc[valid_idx], params,
            )
            scores.append(metric(y.iloc[valid_idx], predictions))

        return np.array(scores)

    if use_optuna:
        def objective(trial):
            params = suggest_params(model_name, trial)
            scores = evaluate(params)
            trial.set_user_attr('fold_scores', scores.tolist())
            return scores.mean()

        study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=config.general.seed),
        )
        study.optimize(objective, n_trials=n_trials)
        params = study.best_params
        scores = np.array(study.best_trial.user_attrs['fold_scores'])
        print(f'\nBest parameters: {params}')
    else:
        params = {}
        scores = evaluate(params)

    if config.logging.fold_scores:
        print('\nCross-validation results:')
        for fold, score in enumerate(scores, start=1):
            print(f'Fold {fold}: {score:.5f}')

    print(f'\nModel: {model_name}')
    print(f'Metric: {config.metric.name}')
    print(f'Mean Score: {scores.mean():.5f}')
    print(f'Std Score: {scores.std():.5f}')

    fitted_model, predictions = fit_predict(X, y, X_test, params)

    submission = pd.DataFrame({
        config.features.id: test_data[config.features.id],
        config.features.target: predictions,
    })
    path = PROJECT_ROOT / config.paths.submission
    path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(path, index=False)
    print(f'\nSubmission saved: {path}')

    return fitted_model, scores
