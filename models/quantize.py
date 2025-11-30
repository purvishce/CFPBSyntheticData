import os
import onnx
import subprocess
import sys
import argparse
from onnxruntime.quantization import quantize_dynamic, QuantType
from pathlib import Path

# Ensure project root is on sys.path so `utils` and other packages load correctly
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.config import Config

def quantize_model():
    parser = argparse.ArgumentParser(description="Quantize ONNX model for GPT-2.")
    parser.add_argument("--onnx-path", type=str, default=None,
                        help="Path to the ONNX model to quantize. If omitted, the script will search common locations under Config.output_dir.")
    parser.add_argument("--export-if-missing", action="store_true",
                        help="Automatically export the model to ONNX using Optimum if missing (requires optimum installed).")
    args = parser.parse_args()

    # Make output directory path absolute
    output_dir = Path(Config.output_dir).resolve()
    # If user gave an explicit path, use that; otherwise search common export paths
    if args.onnx_path:
        onnx_model_path = Path(args.onnx_path).resolve()
    else:
        candidates = [
            output_dir / "model.onnx",
            output_dir / "onnx" / "model.onnx",
            output_dir / "onnx" / "model.onnx",
            output_dir / "model.onnx"
        ]
        # Unique
        seen = set()
        candidates = [p for p in candidates if str(p) not in seen and not seen.add(str(p))]
        onnx_model_path = None
        for p in candidates:
            if p.is_file():
                onnx_model_path = p
                break
    quantized_model_path = output_dir / "model_quant.onnx"

    # If still not found try optionally exporting it
    if onnx_model_path is None or not onnx_model_path.is_file():
        if args.export_if_missing:
            print("ONNX model not found. Attempting to export via Optimum CLI...")
            # Use optimum exporters CLI to export to ONNX (text generation models)
            try:
                subprocess.check_call([
                    sys.executable,
                    "-m",
                    "optimum.exporters.onnx",
                    "--model",
                    str(output_dir),
                    str(output_dir / "onnx"),
                    "--task",
                    "text-generation",
                    "--opset",
                    "18",
                    "--device",
                    "cpu",
                ])
                # re-evaluate candidate path
                candidate = output_dir / "onnx" / "model.onnx"
                if candidate.is_file():
                    onnx_model_path = candidate
                else:
                    print("Export completed, but ONNX model was not found at the expected location.")
            except Exception as e:
                print("Automatic ONNX export failed:", e)
        else:
            raise FileNotFoundError(
                f"ONNX model not found in expected locations under: {output_dir}\nTry exporting the model first or pass --onnx-path."
            )
    if onnx_model_path is None or not onnx_model_path.is_file():
        raise FileNotFoundError(
            f"ONNX model not found. Looked under: {output_dir}\n"
            f" - {output_dir / 'model.onnx'}\n"
            f" - {output_dir / 'onnx' / 'model.onnx'}\n\n"
            "If you exported with the Optimum CLI, the model may be under <output_dir>/onnx/.\n"
            "Export using Optimum with: python -m optimum.exporters.onnx -m <model-dir> <output-dir>/onnx --task text-generation --opset 18"
        )

    print("Quantizing ONNX model:", onnx_model_path)
    quantize_dynamic(
        model_input=str(onnx_model_path),
        model_output=str(quantized_model_path),
        weight_type=QuantType.QInt8
    )

    print("Quantized ONNX model saved at:", quantized_model_path)

if __name__ == "__main__":
    # Ensure working directory does not affect relative paths
    # Run script from project root: c:\DEV\Projects\CFPBSyntheticData
    quantize_model()
