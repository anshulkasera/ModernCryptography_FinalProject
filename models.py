import torch
import torch.nn as nn

class LogisticRegressionModel(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.linear = nn.Linear(num_features, 1)

    def forward(self, data):
        return self.linear(data)  # returns a logit


class CreditRiskMLP(nn.Module):
    def __init__(self, num_features=6, hidden_sizes=(8,)):
        super().__init__()

        layers = []
        input_size = num_features

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            input_size = hidden_size

        layers.append(nn.Linear(input_size, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, data):
        return self.network(data)  # returns a logit