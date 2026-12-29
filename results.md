| Model                                                                        |      CV |  CV STD | Best LB |
| ---------------------------------------------------------------------------- | ------: | ------: | ------: |
| LogisticRegression - бейзлайн (6 признаков, OrdinalEncoder)                  | 0.78563 | 0.00970 | 0.76555 |
| KNeighbours (6 признаков, OrdinalEncoder)                                    | 0.69245 | 0.03495 | 0.76555 |
| DecisionTree (6 признаков, OrdinalEncoder)                                   | 0.79007 | 0.02752 | 0.75837 |
| RandomForest (6 признаков, OrdinalEncoder)                                   | 0.81480 | 0.01096 | 0.77511 |
| CatBoost (6 признаков, OrdinalEncoder)                                       | 0.83164 | 0.01479 | 0.76555 |
| LightGBM (6 признаков, OrdinalEncoder)                                       | 0.82601 | 0.02531 | 0.74641 |
| XGBoost (6 признаков, OrdinalEncoder)                                        | 0.82265 | 0.02220 | 0.75837 |
| MLP (6 признаков, OrdinalEncoder, 16 нейронов, Adam)                         | 0.79010 | 0.01599 | 0.77511 |
| CatBoost (6 признаков, медиана, мода, OneHotEncoder)                         | 0.83725 | 0.01715 | 0.78468 |
| CatBoost (6 признаков, Optuna, 500 итераций, depth=6)                        | 0.85072 | 0.01368 | 0.78468 |
| DecisionTree (Optuna, Title, gini, max_depth=10)                             | 0.83837 | 0.02702 | 0.75837 |
| RandomForest (Optuna, Title, 500 деревьев, max_depth=16)                     | 0.84174 | 0.01268 | 0.77891 |
| CatBoost (Optuna, Title, 600 итераций, depth=5)                              | 0.85522 | 0.00653 | 0.76315 |
| LightGBM (Optuna, Title, 400 деревьев, num_leaves=52)                        | 0.85184 | 0.02100 | 0.75598 |
| XGBoost (Optuna, Title, 100 деревьев, max_depth=6)                           | 0.85296 | 0.01801 | 0.75837 |
| KNeighbours (Optuna, Title, Deck, FamilySize, k=5, manhattan, distance)      | 0.79014 | 0.01630 | 0.76555 |
| MLP (Optuna, Title, Deck, FamilySize, 32 нейрона, dropout=0.5, AdamW)        | 0.84734 | 0.01739 | 0.78229 |
| Averaging (CatBoost, RandomForest, LogisticRegression)                       | 0.83837 | 0.01168 | 0.77033 |
| Voting (CatBoost, RandomForest, LogisticRegression)                          | 0.83500 | 0.01229 | 0.77511 |
| Stacking (CatBoost, RandomForest, LogisticRegression через LinearRegression) | 0.84174 | 0.01453 | 0.76315 |
| Stacking (CatBoost, RandomForest, LogisticRegression через Ridge)            | 0.84062 | 0.01321 | 0.76315 |
