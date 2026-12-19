import os
import sys

import onnxruntime as ort

available = ort.get_available_providers()
print(f"ONNX Runtime {ort.__version__}; available providers: {available}", flush=True)
if "CUDAExecutionProvider" not in available:
    print("CUDAExecutionProvider is unavailable; refusing to fall back to CPU.", file=sys.stderr)
    sys.exit(1)
if len(sys.argv) == 1:
    sys.exit(0)

os.execvp(sys.argv[1], sys.argv[1:])
