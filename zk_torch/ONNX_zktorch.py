import json
import os
import sys

import numpy as np
import onnx
import torch
import torch.nn as nn
from onnx import TensorProto, helper, numpy_helper

from load_data import load_data_financial
from models import CreditRiskMLP, LogisticRegressionModel
#This is ai, obviously, since the original onnx.py doesnt work for zktorch use this one.. This also works with ezkl
OPSET = 10      # same as zk-torch's sample.onnx (use 13 if the checker complains)
IR_VERSION = 5  # same as sample.onnx


def build_onnx(linears, in_dim, relu_between):
    nodes, inits = [], []
    prev = "input"
    for k, lin in enumerate(linears):
        W = lin.weight.detach().cpu().numpy().T.copy().astype(np.float32)  # [in, out]
        b = lin.bias.detach().cpu().numpy().astype(np.float32)             # [out]
        wname, bname = f"onnx::MatMul_{k}", f"lin{k}.bias"
        inits += [numpy_helper.from_array(W, wname), numpy_helper.from_array(b, bname)]

        mm_out, add_out = f"/lin{k}/MatMul_output_0", f"/lin{k}/Add_output_0"
        nodes.append(helper.make_node("MatMul", [prev, wname], [mm_out], name=f"/lin{k}/MatMul"))
        nodes.append(helper.make_node("Add", [bname, mm_out], [add_out], name=f"/lin{k}/Add"))
        prev = add_out

        if relu_between and k < len(linears) - 1:
            relu_out = f"/relu{k}/Relu_output_0"
            nodes.append(helper.make_node("Relu", [prev], [relu_out], name=f"/relu{k}/Relu"))
            prev = relu_out

    nodes[-1].output[0] = "output"  # name the final tensor "output"

    graph = helper.make_graph(
        nodes, "model",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [in_dim])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [linears[-1].out_features])],
        inits,
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])
    m.ir_version = IR_VERSION
    onnx.checker.check_model(m)
    return m


X_train, X_test, y_train, y_test, scaler = load_data_financial()
num_features = X_train.shape[1]

# Pick which model to prove
if len(sys.argv) < 2 or sys.argv[1] not in ("credit_s","credit_m","credit_l", "logistic"):
    print("Please enter correct parameters: credit_(size) | logistic")
    sys.exit(1)

if sys.argv[1] == "credit_s":
    model = CreditRiskMLP(num_features)
    model.load_state_dict(torch.load("checkpoints/credit_risk_small_mlp.pth"))
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    relu_between = True
elif sys.argv[1] == "credit_m":
    model = CreditRiskMLP(num_features, hidden_sizes=(16, 8))
    model.load_state_dict(torch.load("checkpoints/credit_risk_medium_mlp.pth"))
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    relu_between = True
elif sys.argv[1] == "credit_l":
    model = CreditRiskMLP(num_features, hidden_sizes=(32, 16))
    model.load_state_dict(torch.load("checkpoints/credit_risk_large_mlp.pth"))
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    relu_between = True
else:
    model = LogisticRegressionModel(num_features)
    model.load_state_dict(torch.load("checkpoints/logistic_model.pth"))
    linears = [model.linear]
    relu_between = False
model.eval()

sample = X_test[0:1]                                  # shape [1, num_features]
x = np.asarray(sample, dtype=np.float32).reshape(-1)  # 1-D input, like sample.onnx

onnx_model = build_onnx(linears, num_features, relu_between)

# Sanity check: the ONNX graph must give the same output as the PyTorch model
with torch.no_grad():
    expected = model(torch.as_tensor(sample, dtype=torch.float32)).numpy().reshape(-1)
try:
    import onnxruntime as ort
    got = ort.InferenceSession(onnx_model.SerializeToString()).run(None, {"input": x})[0].reshape(-1)
    assert np.allclose(expected, got, atol=1e-5), f"mismatch: torch={expected} onnx={got}"
    print("onnxruntime check OK:", got)
except ImportError:
    print("onnxruntime not installed, skipped check. PyTorch output:", expected)

os.makedirs("ONNX", exist_ok=True)
onnx.save(onnx_model, os.path.join("ONNX", "model_zktorch.onnx"))

with open(os.path.join("ONNX", "input_zktorch.json"), "w") as f:
    json.dump({"input_data": [x.tolist()]}, f)


print("nodes:", [n.op_type for n in onnx_model.graph.node])
