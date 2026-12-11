import argparse
import asyncio
import json
import time
from pathlib import Path
import os

# Windows compatibility: EZKL expects HOME and a local repository path.
# macOS/Linux already provide HOME, so this only runs on Windows.
if os.name == "nt":
    user_profile = os.environ["USERPROFILE"]
    os.environ.setdefault("HOME", user_profile)
    os.environ.setdefault("EZKL_REPO_PATH", os.path.join(user_profile, ".ezkl"))
    os.makedirs(os.environ["EZKL_REPO_PATH"], exist_ok=True)
import ezkl


PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_NAMES = ["logistic", "credit_small", "credit_medium", "credit_large", "credit_very_large", "credit_very_small", "credit_weird"]


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_name", choices=MODEL_NAMES)
    args = parser.parse_args()

    model_dir = ARTIFACTS_DIR / args.model_name

    onnx_path = model_dir / "network.onnx"
    input_path = model_dir / "input.json"
    settings_path = model_dir / "settings.json"
    circuit_path = model_dir / "network.ezkl"
    srs_path = model_dir / "kzg.srs"
    vk_path = model_dir / "vk.key"
    pk_path = model_dir / "pk.key"
    witness_path = model_dir / "witness.json"
    proof_path = model_dir / "proof.json"
    benchmark_path = model_dir / "benchmark.json"

    if not onnx_path.exists() or not input_path.exists():
        raise FileNotFoundError(
            f"Missing ONNX export for {args.model_name}. "
            f"Run: python ONNX.py {args.model_name}"
        )

    start = time.perf_counter()
    run_args = ezkl.PyRunArgs()
    run_args.input_visibility = "hashed"
    run_args.param_visibility = "fixed"
    run_args.output_visibility = "public"

    ezkl.gen_settings(
        str(onnx_path),
        str(settings_path),
        py_run_args=run_args,
    )
    ezkl.compile_circuit(str(onnx_path), str(circuit_path), str(settings_path))
    compile_seconds = time.perf_counter() - start

    start = time.perf_counter()
    await ezkl.get_srs(settings_path=str(settings_path), srs_path=str(srs_path))
    srs_seconds = time.perf_counter() - start

    start = time.perf_counter()
    ezkl.setup(str(circuit_path), str(vk_path), str(pk_path), str(srs_path))
    setup_seconds = time.perf_counter() - start

    start = time.perf_counter()
    ezkl.gen_witness(
        str(input_path),
        str(circuit_path),
        str(witness_path),
        str(vk_path),
        str(srs_path),
    )
    witness_seconds = time.perf_counter() - start

    start = time.perf_counter()
    ezkl.prove(
        str(witness_path),
        str(circuit_path),
        str(pk_path),
        str(proof_path),
        str(srs_path),
    )
    proof_seconds = time.perf_counter() - start

    start = time.perf_counter()
    proof_valid = ezkl.verify(
        str(proof_path),
        str(settings_path),
        str(vk_path),
        str(srs_path),
    )
    verification_seconds = time.perf_counter() - start

    results = {
        "model": args.model_name,
        "proof_valid": proof_valid,
        "compile_seconds": round(compile_seconds, 4),
        "srs_seconds": round(srs_seconds, 4),
        "setup_seconds": round(setup_seconds, 4),
        "witness_seconds": round(witness_seconds, 4),
        "proof_seconds": round(proof_seconds, 4),
        "verification_seconds": round(verification_seconds, 4),
        "proof_size_bytes": proof_path.stat().st_size,
    }

    with open(benchmark_path, "w") as file:
        json.dump(results, file, indent=2)

    print(f"Proof valid: {proof_valid}")
    print(json.dumps(results, indent=2))
    print(f"Saved benchmark to {benchmark_path}")


if __name__ == "__main__":
    asyncio.run(main())