import argparse
import copy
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

# The hashed-input experiment overwrote the current medium artifacts.
# The original private-input artifacts were preserved in this backup directory.
PRIVATE_ARTIFACT_DIRS = {
    "logistic": ARTIFACTS_DIR / "logistic",
    "credit_small": ARTIFACTS_DIR / "credit_small",
    "credit_medium": ARTIFACTS_DIR / "credit_medium_private_baseline",
    "credit_large": ARTIFACTS_DIR / "credit_large",
}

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


def test_private_model(model_name):
    model_dir = PRIVATE_ARTIFACT_DIRS[model_name]

    proof_path = model_dir / "proof.json"
    tampered_proof_path = model_dir / "proof_tampered_output.json"
    settings_path = model_dir / "settings.json"
    vk_path = model_dir / "vk.key"
    srs_path = model_dir / "kzg.srs"

    with open(proof_path) as file:
        proof = json.load(file)

    # Test 1: six feature values are private; only the output is public.
    private_inputs_confirmed = (
        len(proof["instances"]) == 1
        and len(proof["instances"][0]) == 1
    )

    # Test 2: the original proof verifies.
    valid_proof_accepted = verify_or_reject(
        proof_path, settings_path, vk_path, srs_path
    )

    # Test 3: alter the public output to a different valid field element.
    tampered_proof = copy.deepcopy(proof)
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

    # Test 4: the proof must not verify under another model's verification key.
    wrong_model_dir = PRIVATE_ARTIFACT_DIRS[WRONG_MODEL[model_name]]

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


def run_standard_tests():
    all_passed = True

    for model_name in MODEL_NAMES:
        all_passed = test_private_model(model_name) and all_passed

    if not all_passed:
        raise RuntimeError("At least one standard security test failed.")

    print("\nAll standard security tests passed.")


def run_commitment_test():
    model_dir = ARTIFACTS_DIR / "credit_medium"

    input_path = model_dir / "input.json"
    proof_path = model_dir / "proof.json"
    settings_path = model_dir / "settings.json"
    circuit_path = model_dir / "network.ezkl"
    vk_path = model_dir / "vk.key"
    pk_path = model_dir / "pk.key"
    srs_path = model_dir / "kzg.srs"

    altered_input_path = model_dir / "input_altered.json"
    altered_witness_path = model_dir / "witness_altered.json"
    altered_proof_path = model_dir / "proof_altered_input.json"
    substituted_proof_path = model_dir / "proof_substituted_commitment.json"

    with open(input_path) as file:
        original_input = json.load(file)

    with open(proof_path) as file:
        original_proof = json.load(file)

    # The hashed mode should reveal one commitment and one output, not raw features.
    private_features_hidden = (
        len(original_proof["instances"]) == 1
        and len(original_proof["instances"][0]) == 2
        and original_proof["pretty_public_inputs"]["inputs"] == []
    )

    # Create a distinct private input.
    altered_input = copy.deepcopy(original_input)
    original_value = altered_input["input_data"][0][0]
    altered_input["input_data"][0][0] = original_value + 0.1

    with open(altered_input_path, "w") as file:
        json.dump(altered_input, file, indent=2)

    # Generate a valid proof for that changed private input.
    ezkl.gen_witness(
        str(altered_input_path),
        str(circuit_path),
        str(altered_witness_path),
        str(vk_path),
        str(srs_path),
    )
    ezkl.prove(
        str(altered_witness_path),
        str(circuit_path),
        str(pk_path),
        str(altered_proof_path),
        str(srs_path),
    )

    with open(altered_proof_path) as file:
        altered_proof = json.load(file)

    original_commitment = original_proof["instances"][0][0]
    altered_commitment = altered_proof["instances"][0][0]

    altered_input_proof_accepted = verify_or_reject(
        altered_proof_path, settings_path, vk_path, srs_path
    )

    # Substitute a valid commitment from the altered proof into the original proof.
    # Verification must reject this mismatched statement.
    substituted_proof = copy.deepcopy(original_proof)
    substituted_proof["instances"][0][0] = altered_commitment

    with open(substituted_proof_path, "w") as file:
        json.dump(substituted_proof, file, indent=2)

    substituted_commitment_rejected = not verify_or_reject(
        substituted_proof_path, settings_path, vk_path, srs_path
    )

    results = {
        "private_features_hidden": private_features_hidden,
        "altered_input_proof_accepted": altered_input_proof_accepted,
        "altered_input_changes_commitment": (
            original_commitment != altered_commitment
        ),
        "substituted_commitment_rejected": substituted_commitment_rejected,
    }

    print("\nHashed input-commitment test")
    print("Original first feature:", original_value)
    print("Altered first feature:", altered_input["input_data"][0][0])

    for test_name, passed in results.items():
        print(f"  {test_name}: {'PASS' if passed else 'FAIL'}")

    if not all(results.values()):
        raise RuntimeError("The commitment-binding test failed.")

    print("\nHashed commitment-binding test passed.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["standard", "commitment"])
    args = parser.parse_args()

    if args.mode == "standard":
        run_standard_tests()
    else:
        run_commitment_test()


if __name__ == "__main__":
    main()