from models import LogisticRegressionModel, CreditRiskMLP
from load_data import load_data_financial
from train import train_model, evaluate_model
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINTS_DIR.mkdir(exist_ok=True)

X_train, X_test, y_train, y_test, scaler = load_data_financial()

logistic_model = LogisticRegressionModel(X_train.shape[1])
train_model(logistic_model, X_train, y_train)
evaluate_model(logistic_model, X_test, y_test)

small_mlp = CreditRiskMLP()
medium_mlp = CreditRiskMLP(hidden_sizes=(16, 8))
large_mlp = CreditRiskMLP(hidden_sizes=(32, 16))
very_large_mlp = CreditRiskMLP(hidden_sizes=(64, 32))
very_small_mlp = CreditRiskMLP(hidden_sizes=(8, 4))
weird_mlp = CreditRiskMLP(hidden_sizes=(64, 4))

train_model(small_mlp, X_train, y_train)
evaluate_model(small_mlp, X_test, y_test)

train_model(medium_mlp, X_train, y_train)
evaluate_model(medium_mlp, X_test, y_test)

train_model(large_mlp, X_train, y_train)
evaluate_model(large_mlp, X_test, y_test)

train_model(very_large_mlp, X_train, y_train)
evaluate_model(very_large_mlp, X_test, y_test)

train_model(very_small_mlp, X_train, y_train)
evaluate_model(very_small_mlp, X_test, y_test)

train_model(weird_mlp, X_train, y_train)
evaluate_model(weird_mlp, X_test, y_test)

torch.save(logistic_model.state_dict(), CHECKPOINTS_DIR / "logistic_model.pth")
torch.save(small_mlp.state_dict(), CHECKPOINTS_DIR / "credit_risk_small_mlp.pth")
torch.save(medium_mlp.state_dict(), CHECKPOINTS_DIR / "credit_risk_medium_mlp.pth")
torch.save(large_mlp.state_dict(), CHECKPOINTS_DIR / "credit_risk_large_mlp.pth")
torch.save(very_large_mlp.state_dict(), CHECKPOINTS_DIR / "credit_risk_very_large_mlp.pth")
torch.save(very_small_mlp.state_dict(), CHECKPOINTS_DIR / "credit_risk_very_small_mlp.pth")
torch.save(weird_mlp.state_dict(), CHECKPOINTS_DIR / "weird_mlp.pth")
