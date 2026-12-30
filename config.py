from pathlib import Path

from omegaconf import OmegaConf


PROJECT_ROOT = Path(__file__).resolve().parent

config = {
    'general': {
        'seed': 42,
    },

    'paths': {
        'train': 'data/train.csv',
        'test': 'data/test.csv',
        'submission': 'submission.csv',
    },

    'features': {
        'target': 'Survived',
        'id': 'PassengerId',
        'numerical': ['Pclass', 'Fare', 'Parch', 'Age', 'FamilySize'],
        'categorical': ['Sex', 'Embarked', 'Title', 'Deck'],
    },

    'preprocessing': {
        'numerical_imputation': 'median',  # 'median', 'mean', 'most_frequent', 'constant'
        'categorical_imputation': 'most_frequent',  # 'most_frequent', 'constant'
        'encoding': 'onehot',  # 'onehot', 'ordinal'
        'scaling': False,  # True, False
    },

    'split': {
        'n_splits': 5,  # 2, 3, 4, ...
        'shuffle': True,  # True, False
        'random_state': '${general.seed}',
    },

    'optuna': {
        'n_trials': 25,  # 1, 2, 3, ...
    },

    # 'CatBoostClassifier', 'RandomForestClassifier', 'LogisticRegression',
    # 'KNeighborsClassifier', 'DecisionTreeClassifier', 'LightGBMClassifier', 'XGBoostClassifier'
    'ensemble_models': [
        'CatBoostClassifier',
        'RandomForestClassifier',
        'LogisticRegression',
    ],

    'models': {
        'LogisticRegression': {
            'alias': 'logreg',
            'fixed_params': {
                'max_iter': 2000,  # 1, 2, 3, ...
                'random_state': '${general.seed}',
            },
        },

        'KNeighborsClassifier': {
            'alias': 'knn',
            'fixed_params': {},
        },

        'DecisionTreeClassifier': {
            'alias': 'dt',
            'fixed_params': {
                'random_state': '${general.seed}',
            },
        },

        'RandomForestClassifier': {
            'alias': 'rf',
            'fixed_params': {
                'random_state': '${general.seed}',
                'n_jobs': -1,  # -1, 1, 2, ...
            },
        },

        'CatBoostClassifier': {
            'alias': 'catboost',
            'fixed_params': {
                'random_seed': '${general.seed}',
                'verbose': 0,  # 0, 1, 2, ...
                'allow_writing_files': False,  # True, False
            },
        },

        'LightGBMClassifier': {
            'alias': 'lightgbm',
            'fixed_params': {
                'random_state': '${general.seed}',
                'n_jobs': -1,  # -1, 1, 2, ...
                'verbosity': -1,  # -1, 0, 1, 2
            },
        },

        'XGBoostClassifier': {
            'alias': 'xgboost',
            'fixed_params': {
                'objective': 'binary:logistic',
                'eval_metric': 'logloss',  # 'logloss', 'error', 'auc', 'aucpr'
                'random_state': '${general.seed}',
                'n_jobs': -1,  # -1, 1, 2, ...
                'verbosity': 0,  # 0, 1, 2, 3
            },
        },

        'MLP': {
            'alias': 'mlp',
            'module': 'mlp',
            'scaling': True,  # True, False
        },

        'Averaging': {'alias': 'avg', 'module': 'ensembles'},
        'Voting': {'alias': 'voting', 'module': 'ensembles'},
        'StackingLinearRegression': {'alias': 'stacking', 'module': 'ensembles'},
        'StackingRidge': {'alias': 'ridge', 'module': 'ensembles'},
    },

    'metric': {
        'name': 'accuracy',  # 'accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1'
    },

    'logging': {
        'prints': True,  # True, False
        'fold_scores': True,  # True, False
    },
}


config = OmegaConf.create(config)
