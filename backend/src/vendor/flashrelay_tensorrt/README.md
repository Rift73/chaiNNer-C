# FlashRelay TensorRT converter

Origin: https://github.com/Rift73/FlashRelay, commit 95c953ccebf662fefcd9cbbe37ee4991b087e2f5,
`converter/flashrelay_convert/`. The files here are copied byte for byte, with no change
from the origin, under the repository's MIT licence (`LICENSE`): the ONNX export with its
graph rewrites and tail range calibration (`onnx_export.py`, `checkpoint.py`, `sizes.py`,
`vendor/flashrelay_arch.py`, architecture versions 1 and 2), the engine recipe
(`engine.py`), the reference check (`reference.py`) and the prebuilt TensorRT plugin
library (`plugins/bin/flashrelay_trt_plugins.dll`, `plugins/bin/libflashrelay_trt_plugins.so`).

chaiNNer-C calls them from `nodes/impl/tensorrt/flashrelay.py`. Its engines do not embed
the plugin library: every process that loads one registers the library once
(`flashrelay.load_plugins`).
