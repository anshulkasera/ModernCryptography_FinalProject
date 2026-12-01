import argparse
import base64
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "artifacts" / "credit_medium"

KEYS_DIR = PROJECT_ROOT / "keys"
REGISTRY_DIR = PROJECT_ROOT / "model_registry"

PRIVATE_KEY_PATH = KEYS_DIR / "model_owner_private.pem"
PUBLIC_KEY_PATH = REGISTRY_DIR / "model_owner_public.pem"
MANIFEST_PATH = REGISTRY_DIR / "credit_medium_hashed_v1.manifest.json"
SIGNATURE_PATH = REGISTRY_DIR / "credit_medium_hashed_v1.manifest.sig"

ARTIFACT_PATHS = {
    "onnx_sha256": MODEL_DIR / "network.onnx",
    "settings_sha256": MODEL_DIR / "settings.json",
    "verification_key_sha256": MODEL_DIR / "vk.key",
}


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            digest.update(chunk)

    return digest.hexdigest()


def canonical_json(data):
    return json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def create_keypair():
    if PRIVATE_KEY_PATH.exists() or PUBLIC_KEY_PATH.exists():
        raise FileExistsError(
            "A model-owner keypair already exists. "
            "Do not generate a new one for the same model authority."
        )

    KEYS_DIR.mkdir(exist_ok=True)
    REGISTRY_DIR.mkdir(exist_ok=True)

    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key()

    PRIVATE_KEY_PATH.write_bytes(
        private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )

    PUBLIC_KEY_PATH.write_bytes(
        public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )

    os.chmod(PRIVATE_KEY_PATH, 0o600)

    print(f"Created private signing key: {PRIVATE_KEY_PATH}")
    print(f"Created public verification key: {PUBLIC_KEY_PATH}")


def build_manifest():
    for label, path in ARTIFACT_PATHS.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing artifact for {label}: {path}")

    with open(MODEL_DIR / "settings.json") as file:
        settings = json.load(file)

    run_args = settings["run_args"]

    return {
        "manifest_type": "approved-zkml-model",
        "model_id": "credit_medium_hashed",
        "version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_architecture": "6 -> 16 -> 8 -> 1",
        "proof_system": "EZKL",
        "claim": (
            "The approved fixed model evaluated a private input bound to "
            "a public commitment and produced a public logit."
        ),
        "input_visibility": run_args["input_visibility"],
        "parameter_visibility": run_args["param_visibility"],
        "output_visibility": run_args["output_visibility"],
        "decision_rule": "Predict class 1 when public logit >= 0; otherwise class 0.",
        "artifacts": {
            label: sha256_file(path)
            for label, path in ARTIFACT_PATHS.items()
        },
    }


def sign_manifest():
    if not PRIVATE_KEY_PATH.exists():
        raise FileNotFoundError(
            "No private signing key found. Run generate-keys first."
        )

    REGISTRY_DIR.mkdir(exist_ok=True)

    private_key = serialization.load_pem_private_key(
        PRIVATE_KEY_PATH.read_bytes(),
        password=None,
    )

    manifest = build_manifest()
    signature = private_key.sign(canonical_json(manifest))

    with open(MANIFEST_PATH, "w") as file:
        json.dump(manifest, file, indent=2, sort_keys=True)

    SIGNATURE_PATH.write_text(base64.b64encode(signature).decode("ascii"))

    print(f"Signed manifest: {MANIFEST_PATH}")
    print(f"Saved signature: {SIGNATURE_PATH}")


def verify_manifest():
    if not MANIFEST_PATH.exists() or not SIGNATURE_PATH.exists():
        raise FileNotFoundError("Manifest/signature missing. Run sign first.")

    if not PUBLIC_KEY_PATH.exists():
        raise FileNotFoundError("Public key missing.")

    with open(MANIFEST_PATH) as file:
        manifest = json.load(file)

    public_key = serialization.load_pem_public_key(PUBLIC_KEY_PATH.read_bytes())
    signature = base64.b64decode(SIGNATURE_PATH.read_text())

    try:
        public_key.verify(signature, canonical_json(manifest))
    except InvalidSignature:
        raise RuntimeError("Manifest signature is INVALID.")

    hash_matches = True

    for label, path in ARTIFACT_PATHS.items():
        current_hash = sha256_file(path)
        expected_hash = manifest["artifacts"][label]
        matches = current_hash == expected_hash
        hash_matches = hash_matches and matches

        print(f"{label}: {'MATCH' if matches else 'MISMATCH'}")

    if not hash_matches:
        raise RuntimeError("Signature is valid, but current model artifacts changed.")

    print("\nManifest signature is valid.")
    print("All approved model artifacts match the signed version.")

def test_manifest_tampering():
    with open(MANIFEST_PATH) as file:
        manifest = json.load(file)

    public_key = serialization.load_pem_public_key(PUBLIC_KEY_PATH.read_bytes())
    signature = base64.b64decode(SIGNATURE_PATH.read_text())

    tampered_manifest = dict(manifest)
    tampered_manifest["version"] = "1.0.1-tampered"

    try:
        public_key.verify(signature, canonical_json(tampered_manifest))
    except InvalidSignature:
        print("Tampered manifest rejected as expected.")
        return

    raise RuntimeError("Tampered manifest was unexpectedly accepted.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=["generate-keys", "sign", "verify", "tamper-test"],
    )
    args = parser.parse_args()

    if args.command == "generate-keys":
        create_keypair()
    elif args.command == "sign":
        sign_manifest()
    elif args.command == "verify":
        verify_manifest()
    else:
        test_manifest_tampering()

if __name__ == "__main__":
    main()