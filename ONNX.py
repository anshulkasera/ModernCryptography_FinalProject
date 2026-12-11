import argparse
import json
from pathlib import Path

import torch

from load_data import load_data_financial
from models import LogisticRegressionModel, CreditRiskMLP


PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

MODEL_CHECKPOINTS = {
    "logistic": "logistic_model.pth",
    "credit_small": "credit_risk_small_mlp.pth",
    "credit_medium": "credit_risk_medium_mlp.pth",
    "credit_large": "credit_risk_large_mlp.pth",
    "credit_very_large": "credit_risk_very_large_mlp.pth",
    "credit_very_small": "credit_risk_very_small_mlp.pth",
    "credit_weird": "weird_mlp.pth",
}


def load_model(model_name, num_features):
    if model_name == "logistic":
        model = LogisticRegressionModel(num_features)
    elif model_name == "credit_small":
        model = CreditRiskMLP(num_features)
    elif model_name == "credit_medium":
        model = CreditRiskMLP(num_features, hidden_sizes=(16, 8))
    elif model_name == "credit_large":
        model = CreditRiskMLP(num_features, hidden_sizes=(32, 16))
    elif model_name == "credit_very_large":
            model = CreditRiskMLP(num_features, hidden_sizes=(64, 32))
    elif model_name == "credit_very_small":
                model = CreditRiskMLP(num_features, hidden_sizes=(8, 4))
    elif model_name == "credit_weird":
                    model = CreditRiskMLP(num_features, hidden_sizes=(64, 4))

    checkpoint_path = CHECKPOINTS_DIR / MODEL_CHECKPOINTS[model_name]
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_name", choices=MODEL_CHECKPOINTS.keys())
    args = parser.parse_args()

    _, X_test, _, _, _ = load_data_financial()
    num_features = X_test.shape[1]

    model = load_model(args.model_name, num_features)
    sample = X_test[0:1]

    model_dir = ARTIFACTS_DIR / args.model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    onnx_path = model_dir / "network.onnx"
    input_path = model_dir / "input.json"

    torch.onnx.export(
        model,
        sample,
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=14,
        dynamo=False,
    )

    with open(input_path, "w") as file:
        json.dump({"input_data": [sample.flatten().tolist()]}, file)

    print(f"Exported {args.model_name} to {model_dir}")


if __name__ == "__main__":
    main()