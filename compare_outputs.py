import json
from pathlib import Path

import torch

from models import CreditRiskMLP, LogisticRegressionModel


PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

MODEL_CONFIGS = {
    "logistic": {
        "checkpoint": "logistic_model.pth",
        "build": lambda: LogisticRegressionModel(6),
    },
    "credit_small": {
        "checkpoint": "credit_risk_small_mlp.pth",
        "build": lambda: CreditRiskMLP(6),
    },
    "credit_medium": {
        "checkpoint": "credit_risk_medium_mlp.pth",
        "build": lambda: CreditRiskMLP(6, hidden_sizes=(16, 8)),
    },
    "credit_large": {
        "checkpoint": "credit_risk_large_mlp.pth",
        "build": lambda: CreditRiskMLP(6, hidden_sizes=(32, 16)),
    },
}


def main():
    all_predictions_match = True

    for model_name, config in MODEL_CONFIGS.items():
        model_dir = ARTIFACTS_DIR / model_name

        with open(model_dir / "input.json") as file:
            input_data = json.load(file)["input_data"]

        with open(model_dir / "proof.json") as file:
            proof = json.load(file)

        model = config["build"]()
        model.load_state_dict(
            torch.load(CHECKPOINTS_DIR / config["checkpoint"], map_location="cpu")
        )
        model.eval()

        sample = torch.tensor(input_data, dtype=torch.float32)

        with torch.no_grad():
            pytorch_logit = model(sample).item()
            pytorch_prediction = int(pytorch_logit >= 0)

        ezkl_logit = float(
            proof["pretty_public_inputs"]["rescaled_outputs"][0][0]
        )
        ezkl_prediction = int(ezkl_logit >= 0)

        difference = abs(pytorch_logit - ezkl_logit)
        predictions_match = pytorch_prediction == ezkl_prediction
        all_predictions_match = all_predictions_match and predictions_match

        print(f"\n{model_name}")
        print(f"  PyTorch logit: {pytorch_logit:.6f}")
        print(f"  EZKL logit:    {ezkl_logit:.6f}")
        print(f"  Difference:    {difference:.6f}")
        print(f"  Predictions match: {predictions_match}")

    if not all_predictions_match:
        raise RuntimeError("At least one PyTorch/EZKL prediction did not match.")

    print("\nAll PyTorch and EZKL predictions match.")


if __name__ == "__main__":
    main()