def suggest_params(model_name, trial):
    if model_name == 'LogisticRegression':
        return {
            'C': trial.suggest_float('C', 0.001, 100, log=True),
            'class_weight': trial.suggest_categorical('class_weight', [None, 'balanced']),
        }

    if model_name == 'KNeighborsClassifier':
        return {
            'n_neighbors': trial.suggest_int('n_neighbors', 1, 31, step=2),
            'weights': trial.suggest_categorical('weights', ['uniform', 'distance']),
            'metric': trial.suggest_categorical('metric', ['euclidean', 'manhattan']),
        }

    if model_name == 'DecisionTreeClassifier':
        return {
            'criterion': trial.suggest_categorical('criterion', ['gini', 'entropy']),
            'max_depth': trial.suggest_int('max_depth', 2, 15),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
        }

    if model_name == 'RandomForestClassifier':
        return {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500, step=100),
            'max_depth': trial.suggest_categorical('max_depth', [None, 3, 5, 8, 12, 16]),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
        }

    if model_name == 'CatBoostClassifier':
        return {
            'iterations': trial.suggest_int('iterations', 100, 600, step=100),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'depth': trial.suggest_int('depth', 3, 8),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),
        }

    if model_name == 'LightGBMClassifier':
        depth = trial.suggest_int('max_depth', 3, 10)
        return {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500, step=100),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'max_depth': depth,
            'num_leaves': trial.suggest_int('num_leaves', 4, min(2 ** depth, 64)),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
        }

    if model_name == 'XGBoostClassifier':
        return {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500, step=100),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'max_depth': trial.suggest_int('max_depth', 2, 8),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        }

    if model_name == 'MLP':
        return {
            'neurons': trial.suggest_categorical('neurons', [8, 16, 32, 64]),
            'dropout': trial.suggest_categorical('dropout', [0.0, 0.1, 0.2, 0.3, 0.5]),
            'activation': trial.suggest_categorical('activation', ['ReLU', 'LeakyReLU', 'GELU', 'Tanh']),
            'optimizer': trial.suggest_categorical('optimizer', ['Adam', 'AdamW', 'SGD', 'RMSprop']),
            'learning_rate': trial.suggest_float('learning_rate', 0.0001, 0.1, log=True),
            'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64, 128]),
            'epochs': trial.suggest_categorical('epochs', [20, 50, 100, 150]),
        }

    raise ValueError(f'Unknown model: {model_name}')
