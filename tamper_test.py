import asyncio
import json
import os
from pathlib import Path

# Windows compatibility for EZKL.
if os.name == "nt":
    user_profile = os.environ["USERPROFILE"]
    os.environ.setdefault("HOME", user_profile)
    os.environ.setdefault("EZKL_REPO_PATH", os.path.join(user_profile, ".ezkl"))
    os.makedirs(os.environ["EZKL_REPO_PATH"], exist_ok=True)

import ezkl


PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

MODEL_NAMES = [
    "logistic",
    "credit_small",
    "credit_medium",
    "credit_large",
]

WRONG_MODEL = {
    "logistic": "credit_small",
    "credit_small": "credit_medium",
    "credit_medium": "credit_large",
    "credit_large": "logistic",
}


def verify_or_reject(proof_path, settings_path, vk_path, srs_path):
    try:
        return bool(
            ezkl.verify(
                str(proof_path),
                str(settings_path),
                str(vk_path),
                str(srs_path),
            )
        )
    except Exception:
        return False


async def test_model(model_name):
    model_dir = ARTIFACTS_DIR / model_name

    proof_path = model_dir / "proof.json"
    tampered_proof_path = model_dir / "proof_tampered_output.json"
    settings_path = model_dir / "settings.json"
    vk_path = model_dir / "vk.key"
    srs_path = model_dir / "kzg.srs"

    with open(proof_path) as file:
        proof = json.load(file)

    # Test 1: privacy audit — only one public value, the output.
    private_inputs_confirmed = (
        len(proof["instances"]) == 1
        and len(proof["instances"][0]) == 1
    )

    # Test 2: original proof must verify.
    valid_proof_accepted = verify_or_reject(
        proof_path, settings_path, vk_path, srs_path
    )

    # Test 3: alter the public output to a different valid field element.
    tampered_proof = proof.copy()
    tampered_proof["instances"] = [row.copy() for row in proof["instances"]]

    original_output = tampered_proof["instances"][0][0]
    altered_output = "01" + ("00" * 31)

    if altered_output == original_output:
        altered_output = "02" + ("00" * 31)

    tampered_proof["instances"][0][0] = altered_output

    with open(tampered_proof_path, "w") as file:
        json.dump(tampered_proof, file, indent=2)

    altered_output_rejected = not verify_or_reject(
        tampered_proof_path, settings_path, vk_path, srs_path
    )

    # Test 4: verify this proof using another model's verification material.
    wrong_model = WRONG_MODEL[model_name]
    wrong_model_dir = ARTIFACTS_DIR / wrong_model

    wrong_model_rejected = not verify_or_reject(
        proof_path,
        wrong_model_dir / "settings.json",
        wrong_model_dir / "vk.key",
        wrong_model_dir / "kzg.srs",
    )

    results = {
        "private_inputs_confirmed": private_inputs_confirmed,
        "valid_proof_accepted": valid_proof_accepted,
        "altered_output_rejected": altered_output_rejected,
        "wrong_model_rejected": wrong_model_rejected,
    }

    print(f"\n{model_name}")
    for test_name, passed in results.items():
        print(f"  {test_name}: {'PASS' if passed else 'FAIL'}")

    return all(results.values())


async def main():
    all_passed = True

    for model_name in MODEL_NAMES:
        all_passed = await test_model(model_name) and all_passed

    if not all_passed:
        raise RuntimeError("At least one security test failed.")

    print("\nAll security tests passed.")


if __name__ == "__main__":
    asyncio.run(main())