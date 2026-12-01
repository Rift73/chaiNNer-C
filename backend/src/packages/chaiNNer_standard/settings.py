from __future__ import annotations

import psutil

from api import NumberSetting, ToggleSetting
from nodes.impl.result_cache import ENABLED, SIZE_MIB, default_size_mib

from . import package

# The Vulkan device GLSL Shader runs on.
VULKAN_DEVICE = "vulkan_device"

package.add_setting(
    ToggleSetting(
        label="Result Cache",
        key=ENABLED,
        description=(
            "Keeps the outputs of nodes that always give the same result for the same"
            " inputs (Load Image, filters, resizes and the like) in memory between runs,"
            " so running a chain again computes only what changed. A change applies at"
            " the next run; turning it off empties the cache."
        ),
        default=True,
    )
)

package.add_setting(
    NumberSetting(
        label="Result Cache Size (MiB)",
        key=SIZE_MIB,
        description=(
            "How much memory the Result Cache may use. When it is full, the least"
            " recently used outputs go first, and an output larger than an eighth of"
            " this size is not kept. Default: the smaller of 2 GiB and 10 % of this"
            f" computer's RAM ({default_size_mib()} MiB here). A smaller size applies"
            " at the next run."
        ),
        default=default_size_mib(),
        min=1,
        max=psutil.virtual_memory().total >> 20,
    )
)

package.add_setting(
    NumberSetting(
        label="Shader GPU",
        key=VULKAN_DEVICE,
        description=(
            "The graphics card GLSL Shader runs on, by its Vulkan device number: 0 is"
            " the first, in the order of NCNN's GPU list. Only relevant with several"
            " graphics cards. With an FFmpeg that cannot be given a card by number, 0"
            " lets the shader filter pick the card itself, and other numbers are"
            " refused."
        ),
        default=0,
        min=0,
        max=15,
    )
)
