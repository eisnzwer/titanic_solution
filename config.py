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
        'numerical_imputation': 'median',
        'categorical_imputation': 'most_frequent',
        'encoding': 'onehot',
        'scaling': False,
    },

    'split': {
        'n_splits': 5,
        'shuffle': True,
        'random_state': '${general.seed}',
    },

    'optuna': {
        'n_trials': 25,
    },

    'ensemble_models': [
        'CatBoostClassifier',
        'RandomForestClassifier',
        'LogisticRegression',
    ],

    'models': {
        'LogisticRegression': {
            'alias': 'logreg',
            'fixed_params': {
                'max_iter': 2000,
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
                'n_jobs': -1,
            },
        },

        'CatBoostClassifier': {
            'alias': 'catboost',
            'fixed_params': {
                'random_seed': '${general.seed}',
                'verbose': 0,
                'allow_writing_files': False,
            },
        },

        'LightGBMClassifier': {
            'alias': 'lightgbm',
            'fixed_params': {
                'random_state': '${general.seed}',
                'n_jobs': -1,
                'verbosity': -1,
            },
        },

        'XGBoostClassifier': {
            'alias': 'xgboost',
            'fixed_params': {
                'objective': 'binary:logistic',
                'eval_metric': 'logloss',
                'random_state': '${general.seed}',
                'n_jobs': -1,
                'verbosity': 0,
            },
        },

        'MLP': {
            'alias': 'mlp',
            'module': 'mlp',
            'scaling': True,
        },

        'Averaging': {'alias': 'avg', 'module': 'ensembles'},
        'Voting': {'alias': 'voting', 'module': 'ensembles'},
        'StackingLinearRegression': {'alias': 'stacking', 'module': 'ensembles'},
        'StackingRidge': {'alias': 'ridge', 'module': 'ensembles'},
    },

    'metric': {
        'name': 'accuracy',
    },

    'logging': {
        'prints': True,
        'fold_scores': True,
    },
}


config = OmegaConf.create(config)
