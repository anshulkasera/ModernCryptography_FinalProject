# Modern Cryptography Final Project

This is a repo for the final project of our team for the cryptography course.

## Verifiable Private Machine-Learning Inference

This project is a prototype for **verifiable, privacy-preserving machine-learning inference** using zero-knowledge proofs.

The central problem is general:

> How can someone verify that an approved ML model produced a claimed prediction without learning the sensitive input data used to make it?

The project uses a credit-risk classifier as a concrete case study because financial features are sensitive and model decisions may need to be audited. However, the architecture applies more broadly to any supported ONNX model where a prover must demonstrate correct inference while protecting input privacy.

Examples include healthcare triage, insurance pricing, fraud detection, identity/risk scoring, and regulated AI decision systems.

## Project Goals

The project investigates five questions:

1. Can a verifier confirm that an ML model was evaluated correctly without re-running the model?
2. Can sensitive input features remain private?
3. Can a proof be bound to a particular hidden input, rather than any input chosen by the prover?
4. Can an auditor confirm that the proof uses an approved model version?
5. What accuracy, proof-generation cost, verification cost, and proof-size tradeoffs arise as model complexity changes?

## General System Design

```text
Private input x + approved model M
              ↓
        ZK proof generation
              ↓
Public output y + proof + optional input commitment
              ↓
       Independent verification
```

The verifier learns that the approved model evaluated the intended input correctly and produced the claimed output. The verifier does not learn the raw private feature vector.

## Credit-Risk Case Study

The implementation uses a binary credit-risk dataset with six financial input features.

The model produces a **logit**:

- Logit `>= 0` corresponds to class `1`.
- Logit `< 0` corresponds to class `0`.

Credit risk is the demonstration workload, not the sole purpose of the project. The same PyTorch → ONNX → EZKL workflow can be applied to other supported inference tasks.

## Models Evaluated

We evaluate one linear baseline and three neural-network sizes.

| Model | Architecture | Parameters | Why include it |
|---|---|---:|---|
| Logistic regression | `6 → 1` | 7 | Lightweight, interpretable baseline |
| Small MLP | `6 → 8 → 1` | 65 | First nonlinear model |
| Medium MLP | `6 → 16 → 8 → 1` | 257 | More expressive model with moderate ZK cost |
| Large MLP | `6 → 32 → 16 → 1` | 769 | Tests whether additional complexity improves utility enough to justify proof cost |

## Why Zero-Knowledge Proofs?

A normal ML prediction requires trusting the party that runs the model. A zero-knowledge proof changes that trust model.

The prover can demonstrate:

> “This approved model produced this public output from my private input.”

without revealing the private input or the model’s intermediate computations.

The project uses EZKL, which compiles an ONNX computation graph into a zero-knowledge circuit and generates proofs of correct execution.

## Privacy Modes

### Private Inputs

The default evaluated configuration uses:

```text
Input visibility:     private
Parameter visibility: fixed
Output visibility:    public
```

This means:

- The six raw applicant features are hidden.
- The model parameters are fixed in the circuit.
- The output logit is public and can be verified.

### Why Fixed Parameters Matter

Without fixed parameters, a prover could potentially use a different set of model weights. Fixed parameters bind the proof to the intended circuit/model.

This provides the claim:

> The fixed approved model evaluated a private input and produced the public output.

### Hashed Input Commitments

Private inputs alone do not prove that a prediction belongs to a particular application record. A dishonest prover could potentially select another favorable private input.

To address this, the project also evaluates hashed input visibility:

```text
Input visibility:     hashed
Parameter visibility: fixed
Output visibility:    public
```

This adds a public cryptographic commitment to the hidden input.

The stronger claim becomes:

> The fixed approved model evaluated the hidden input corresponding to this public commitment and produced this public output.

The raw feature values remain hidden, but the proof is now bound to one specific committed input.

## EZKL End-to-End Pipeline

```text
Train PyTorch model
        ↓
Save model checkpoint
        ↓
Export trained model to ONNX
        ↓
Compile ONNX graph with EZKL
        ↓
Generate witness and zero-knowledge proof
        ↓
Verify proof, privacy properties, and model authorization
```

## EZKL Baseline Results: Private Inputs

All values below use private inputs, fixed model parameters, public outputs, and three proof-generation runs per model. Proof and verification times are medians.

| Model | Test accuracy | Median proof time | Median verification time | Median proof size |
|---|---:|---:|---:|---:|
| Logistic regression | 80.85% | 9.66 s | 0.093 s | 17,355 B |
| Small MLP | 81.67% | 10.57 s | 0.080 s | 17,343 B |
| Medium MLP | **81.77%** | **9.40 s** | 0.073 s | 17,384 B |
| Large MLP | 81.75% | 10.66 s | 0.075 s | 17,353 B |

### Interpretation

The medium MLP achieved the highest observed classification accuracy in this case study. The large MLP added parameters but did not improve accuracy.

The proof times for these compact circuits are relatively close and subject to local hardware variation. The key result is that all four models generated proofs of roughly 17 KB and verified in under 0.1 seconds.

This shows that modest nonlinear models can remain practical for local zero-knowledge inference.

## Input-Commitment Results

The medium model was also evaluated with hashed input commitments.

| Medium-model mode | Median proof time | Median verification time | Median proof size |
|---|---:|---:|---:|
| Private input only | 9.40 s | 0.073 s | 17,384 B |
| Hashed input commitment | 13.33 s | 0.091 s | 21,783 B |

### Interpretation

Adding input binding increased:

- Median proof-generation time by approximately **42%**.
- Proof size by approximately **25%**.

Verification remained below 0.1 seconds.

This is the expected tradeoff: stronger cryptographic guarantees require additional circuit work. The hashed configuration is more expensive, but it prevents a prover from presenting a valid decision proof as though it belonged to a different hidden application.

## Security Evaluation

### 1. Valid-Proof Verification

**Why:** Establish that the normal ZK inference workflow works.

**Test:** Generate proofs for all four models and verify them with their corresponding verification material.

**Result:** All valid proofs were accepted.

**Interpretation:** The verifier can independently confirm correct execution of each compiled model.

### 2. Output-Tampering Test

**Why:** Demonstrate that an attacker cannot change a claimed prediction after proof generation.

**Test:** Copy a valid proof and replace its public output with another valid field element.

**Result:** Verification rejected every altered-output proof.

**Interpretation:** The public prediction is cryptographically bound to the proof.

### 3. Wrong-Model Verification Test

**Why:** Demonstrate that proofs are tied to a specific model/circuit.

**Test:** Verify each model’s proof using another model’s verification material.

**Result:** Every mismatched verification attempt was rejected.

**Interpretation:** A valid proof for one model cannot be reused as a proof for another model.

### 4. Private-Input Audit

**Why:** Confirm that raw features are not accidentally made public.

**Test:** Inspect the public instance values in generated proofs.

**Result:** Private-input proofs expose only the public output logit.

**Interpretation:** The six financial feature values remain hidden from the verifier.

### 5. Hashed Commitment-Binding Test

**Why:** Demonstrate that the hashed-input proof is bound to a specific hidden input.

**Test:**

1. Modify one private feature in a copied input.
2. Generate a new valid proof.
3. Confirm that the public commitment changes.
4. Substitute the new commitment into the original proof.
5. Attempt verification.

**Result:**

- The changed input produced a different commitment.
- The valid proof for the changed input verified successfully.
- The original proof with the substituted commitment was rejected.

**Interpretation:** A prover cannot reuse a prediction/proof while claiming that it belongs to another committed private input.

## Quantization Validation

EZKL quantizes model computations when compiling an ONNX model into a zero-knowledge circuit.

To ensure that quantization did not change the demonstrated decisions, the project compares:

- the original PyTorch logit;
- EZKL’s decoded public output;
- the final binary classification.

For one proof input from each final model:

- All PyTorch and EZKL binary predictions matched.
- The largest observed logit difference was approximately `0.0106`.

### Interpretation

The zero-knowledge circuit uses quantized arithmetic, so exact floating-point agreement is not expected. However, the observed differences did not change the demonstrated binary decisions.

## Signed Model-Version Manifest

A ZK proof establishes that a circuit was evaluated correctly. It does not, by itself, establish that the circuit is a model version approved by a trusted owner.

To add model authorization, the project creates a signed model-version manifest.

### Why This Matters

Without an authorization layer, someone could create a different model and verification key, then claim that it represents the approved system.

The signed manifest provides a trust chain:

```text
Model owner signs approved model version
        ↓
Auditor verifies signature and artifact hashes
        ↓
Auditor verifies the ZK proof
```

### Manifest Contents

The manifest contains SHA-256 hashes of:

- the ONNX model;
- the EZKL settings;
- the EZKL verification key.

It also records:

- model identifier and version;
- architecture;
- visibility configuration;
- decision rule;
- proof-system metadata.

The manifest is signed with Ed25519.

### Manifest Security Test

**Why:** Confirm that model approval metadata cannot be modified after signing.

**Test:** Change the manifest version field while retaining the original signature.

**Result:** Signature verification rejected the tampered manifest.

**Interpretation:** An auditor can detect changes to the approved model metadata or artifact hashes.

### Public Registry Files

```text
model_registry/
├── model_owner_public.pem
├── credit_medium_hashed_v1.manifest.json
└── credit_medium_hashed_v1.manifest.sig
```

The signing private key is stored locally in `keys/` and is intentionally excluded from version control.

## Setup

Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

The project requires PyTorch, ONNX, EZKL, NumPy, and `cryptography`.

## Running the Project

Train and save the models:

```bash
python main.py
```

For the EZKL workflow, export a model to ONNX:

```bash
python ONNX.py logistic
python ONNX.py credit_small
python ONNX.py credit_medium
python ONNX.py credit_large
```

Compile, prove, verify, and benchmark a model:

```bash
python ezklTest.py credit_medium
```

Run standard private-input security tests:

```bash
python tamper_test.py standard
```

Run the hashed input-commitment test:

```bash
python tamper_test.py commitment
```

Compare PyTorch and EZKL outputs:

```bash
python compare_outputs.py
```

Generate, sign, and verify the model-version manifest:

```bash
python model_manifest.py generate-keys
python model_manifest.py sign
python model_manifest.py verify
python model_manifest.py tamper-test
```

### Export a model for both ZKTorch and EZKL

Use `ONNX_zktorch.py` to export a trained checkpoint as an ONNX graph that both frameworks can read. It also writes the matching `input.json` file.

1. Run `python main.py` from the project root to generate the checkpoints, if you have not already done so.
2. Copy `ONNX_zktorch.py` from its storage directory into its parent directory, alongside `main.py`. Run the exporter from that parent directory.
3. Choose one model argument from the table below. For example, to export the medium MLP, run `python ONNX_zktorch.py credit_m`.

| Model | Argument for `ONNX_zktorch.py` |
|---|---|
| Logistic regression | `logistic` |
| Small MLP | `credit_s` |
| Medium MLP | `credit_m` |
| Large MLP | `credit_l` |

### Run ZKTorch on the exported model

1. Follow the setup instructions in the [official ZKTorch repository](https://github.com/uiuc-kang-lab/zk-torch#prerequisites).
2. Start with **this project's example `config.yaml` and supplied challenge file**. Update the following entries in the YAML file to use absolute paths on your machine. Keep the exported model and input from the same run.

   | Configuration key | File to use |
   |---|---|
   | `model_path` | The exported ONNX model |
   | `input_path` | The matching `input.json` |
   | `ptau_path` | This project's supplied Powers of Tau challenge file |

3. From the ZKTorch repository root, run the prover, replacing the example path with the location of your edited configuration.

   ```bash
   cargo run --release --bin zk_torch --features fold -- "/absolute/path/to/config.yaml"
   ```

## Project Structure

```text
.
├── models.py                  # PyTorch model definitions
├── train.py                   # Training and evaluation helpers
├── main.py                    # Trains and saves all model checkpoints
├── ONNX.py                    # Loads a checkpoint and exports ONNX/input data
├── ezklTest.py                # Compiles, proves, verifies, and benchmarks EZKL inference
├── tamper_test.py             # Security and commitment-binding experiments
├── compare_outputs.py         # PyTorch/EZKL output consistency check
├── model_manifest.py          # Ed25519 model authorization workflow
├── checkpoints/               # Generated model weights; ignored by Git
├── artifacts/                 # Generated circuits, proofs, keys, and benchmarks; ignored by Git
├── model_registry/            # Public manifest, signature, and public key
└── keys/                      # Private signing key; ignored by Git
```

## Limitations

- Timings were measured locally and can vary by hardware and system load.
- The project demonstrates compact classifiers; substantially larger models may have much higher proving cost.
- A ZK proof verifies correct execution, not model fairness, regulatory compliance, or training-data quality.
- A hashed commitment binds a proof to an input but does not prove that the input was truthfully obtained from external documents.
- Low-entropy inputs can require application-specific salting or nonce design before using commitments in production.
- The local signing key demonstrates authorization mechanics; a production deployment would require key rotation, revocation, access control, and secure key storage.

## Future Work

- Extend the EZKL and ZKTorch comparison to additional models and privacy configurations.
- Support batched proofs for multiple decisions.
- Deploy an EVM verifier and measure on-chain verification cost.
- Add a signed model registry with key rotation and model-version revocation.
- Add application-specific salts or nonces to input-commitment workflows.
- Prove policy constraints in-circuit, such as an approval threshold.
- Evaluate larger supported models and additional application domains.

## Summary

This project demonstrates a layered approach to trustworthy ML inference:

1. **Zero-knowledge inference correctness:** the model executed correctly.
2. **Private inputs:** sensitive features remain hidden.
3. **Input commitment binding:** the proof is tied to a specific hidden input.
4. **Fixed model parameters:** the proof uses the intended circuit.
5. **Signed model authorization:** the circuit corresponds to a model version approved by a trusted owner.

The credit-risk classifier is the case study, but the cryptographic architecture is designed as a general pattern for private, verifiable, and auditable machine-learning inference.
