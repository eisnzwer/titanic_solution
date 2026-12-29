import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import config
from pipeline import run_experiment


class MLP(nn.Module):
    def __init__(self, inputs, neurons, dropout=0.0, activation='ReLU'):
        super().__init__()

        self.layer1 = nn.Linear(inputs, neurons)
        self.bn1 = nn.BatchNorm1d(neurons)

        self.layer2 = nn.Linear(neurons, neurons)
        self.bn2 = nn.BatchNorm1d(neurons)

        self.layer3 = nn.Linear(neurons, neurons)
        self.bn3 = nn.BatchNorm1d(neurons)

        self.activation = getattr(nn, activation)()
        self.dropout = nn.Dropout(p=dropout)
        self.output = nn.Linear(neurons, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.bn1(x)
        x = self.activation(x)
        x = self.dropout(x)

        x = self.layer2(x)
        x = self.bn2(x)
        x = self.activation(x)
        x = self.dropout(x)

        x = self.layer3(x)
        x = self.bn3(x)
        x = self.activation(x)
        x = self.dropout(x)

        return self.output(x)


def train(model, X, y, optimizer_name, learning_rate, epochs, batch_size):
    model.train()
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(np.asarray(y), dtype=torch.float32).reshape(-1, 1)

    batches = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)

    optimizer_class = getattr(torch.optim, optimizer_name)
    optimizer = optimizer_class(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    for _ in range(epochs):
        for x_batch, y_batch in batches:
            optimizer.zero_grad()
            output = model(x_batch)
            loss = loss_fn(output, y_batch)
            loss.backward()
            optimizer.step()

        scheduler.step()


@torch.no_grad()
def predict(model, X):
    model.eval()
    X = torch.tensor(X, dtype=torch.float32)
    probabilities = torch.sigmoid(model(X))
    return (probabilities > 0.5).int().flatten().numpy()


def fit_predict(preprocessor, X_train, y_train, X_eval, params):
    X_train = preprocessor.fit_transform(X_train)
    X_eval = preprocessor.transform(X_eval)

    torch.manual_seed(config.general.seed)
    model = MLP(
        inputs=X_train.shape[1],
        neurons=params['neurons'],
        dropout=params['dropout'],
        activation=params['activation'],
    )
    train(
        model, X_train, y_train,
        optimizer_name=params['optimizer'],
        learning_rate=params['learning_rate'],
        epochs=params['epochs'],
        batch_size=params['batch_size'],
    )
    predictions = predict(model, X_eval)
    return (preprocessor, model), predictions


def run(model_name='MLP'):
    return run_experiment(model_name, fit_predict)
