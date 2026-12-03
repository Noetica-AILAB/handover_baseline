#!/usr/bin/env python3
"""Build the two Fast-FoundationStereo engines with TensorRT's Python API."""

import argparse
import math
from pathlib import Path
import sys
import tempfile


FEATURE_INPUTS = {"left", "right"}
FEATURE_OUTPUTS = {
    "features_left_04", "features_left_08", "features_left_16",
    "features_left_32", "features_right_04", "stem_2x",
}
POST_INPUTS = FEATURE_OUTPUTS | {"gwc_volume"}


# 读取构建参数。
def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Build feature_runner.engine and post_runner.engine from the static "
            "ONNX files exported by Fast-FoundationStereo/scripts/make_onnx.py. "
            "Select the physical GPU with CUDA_VISIBLE_DEVICES before starting."
        )
    )
    parser.add_argument("--onnx-dir", type=Path, required=True)
    parser.add_argument(
        "--workspace-gib", type=float, default=None,
        help="Optional workspace limit in GiB; unset uses TensorRT's default.",
    )
    return parser.parse_args()


# 将单个 ONNX 构建并保存为 TensorRT 引擎。
def build_one(trt, logger, onnx_path, workspace_bytes, inputs, outputs):
    print(f"\nBuilding {onnx_path.name}", flush=True)
    builder = trt.Builder(logger)
    # TensorRT 10 networks have explicit batch dimensions by default.
    # Leave STRONGLY_TYPED disabled so FP16 tactic selection remains available.
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"Failed to parse {onnx_path}:\n{errors}")

    actual_inputs = {network.get_input(i).name for i in range(network.num_inputs)}
    actual_outputs = {network.get_output(i).name for i in range(network.num_outputs)}
    if actual_inputs != inputs or actual_outputs != outputs:
        raise ValueError(
            f"Unexpected ONNX I/O for {onnx_path.name}: "
            f"inputs={sorted(actual_inputs)}, outputs={sorted(actual_outputs)}. "
            "Use the two-stage make_onnx.py export."
        )
    for i in range(network.num_inputs):
        tensor = network.get_input(i)
        shape = tuple(tensor.shape)
        print(f"  input {tensor.name}: {shape}, {tensor.dtype}", flush=True)
        if any(dim <= 0 for dim in shape):
            raise ValueError(
                f"Dynamic input {tensor.name}: {shape}. "
                "This helper expects a static two-stage ONNX export."
            )

    config = builder.create_builder_config()
    if workspace_bytes is not None:
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    config.set_flag(trt.BuilderFlag.FP16)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build {onnx_path.name}; see its log above.")
    serialized_plan = bytes(plan)
    if not serialized_plan:
        raise RuntimeError(f"TensorRT returned an empty engine for {onnx_path.name}")

    # Verify that this runtime can load the plan before replacing an engine file.
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized_plan)
    if engine is None:
        raise RuntimeError(f"Could not deserialize the new engine for {onnx_path.name}")
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        print(
            f"  engine {engine.get_tensor_mode(name)} {name}: "
            f"{tuple(engine.get_tensor_shape(name))}, {engine.get_tensor_dtype(name)}",
            flush=True,
        )

    engine_path = onnx_path.with_suffix(".engine")
    with tempfile.NamedTemporaryFile(
        prefix=engine_path.name + ".", suffix=".tmp", dir=engine_path.parent, delete=False
    ) as handle:
        handle.write(serialized_plan)
        temporary_path = Path(handle.name)
    temporary_path.replace(engine_path)
    print(f"Saved {engine_path} ({engine_path.stat().st_size / 1024**2:.1f} MiB)", flush=True)


# 选择 GPU 并依次构建两个引擎。
def main():
    args = parse_args()
    if args.workspace_gib is not None and (
        not math.isfinite(args.workspace_gib) or args.workspace_gib <= 0
    ):
        raise ValueError("--workspace-gib must be a positive finite number")
    onnx_dir = args.onnx_dir.expanduser().resolve()
    for name in ("feature_runner.onnx", "post_runner.onnx", "onnx.yaml"):
        path = onnx_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty export file: {path}")

    import torch
    import tensorrt as trt

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Run in a GPU-enabled terminal and check "
            "CUDA_VISIBLE_DEVICES / nvidia-smi."
        )
    if trt.__version__.split(".", 1)[0] != "10":
        raise RuntimeError(f"This helper targets TensorRT 10.x, found {trt.__version__}")
    torch.cuda.set_device(0)
    print(f"GPU cuda:0: {torch.cuda.get_device_name(0)}", flush=True)
    workspace = (
        "TensorRT default (no explicit limit)"
        if args.workspace_gib is None else f"{args.workspace_gib:g} GiB"
    )
    print(f"TensorRT: {trt.__version__}; workspace: {workspace}", flush=True)
    print(f"Engine directory: {onnx_dir}", flush=True)
    logger = trt.Logger(trt.Logger.INFO)
    workspace_bytes = (
        None if args.workspace_gib is None else int(args.workspace_gib * 1024**3)
    )
    build_one(
        trt, logger, onnx_dir / "feature_runner.onnx", workspace_bytes,
        FEATURE_INPUTS, FEATURE_OUTPUTS,
    )
    build_one(
        trt, logger, onnx_dir / "post_runner.onnx", workspace_bytes,
        POST_INPUTS, {"disp"},
    )
    print("Both engines are built. Validate stereo inference before launching ROS.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
