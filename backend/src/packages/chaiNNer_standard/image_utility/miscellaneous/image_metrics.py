from __future__ import annotations

import math

import cv2
import numpy as np

from nodes.impl.native_analysis import binary, calculate_ssim, mean
from nodes.impl.native_color_complete import cvt_color
from nodes.properties.inputs import ImageInput
from nodes.properties.outputs import NumberOutput
from nodes.utils.utils import get_h_w_c

from .. import miscellaneous_group


@miscellaneous_group.register(
    schema_id="chainner:image:image_metrics",
    name="Image Metrics",
    description=(
        "Calculate image quality metrics (MSE, PSNR, SSIM) between two images. "
        "SSIM ranges from -1 to 1 and is NaN when either image dimension is below 11 pixels."
    ),
    icon="MdOutlineAssessment",
    inputs=[
        ImageInput("Original Image"),
        ImageInput("Comparison Image"),
    ],
    outputs=[
        NumberOutput(
            "MSE",
            output_type="""
                if Input0 == Input1 {
                    0..1
                } else {
                    error("The images must have the same size and number of channels.")
                }
            """,
        ),
        NumberOutput("PSNR", output_type="0.."),
        NumberOutput("SSIM", output_type="-1..1 | nan"),
    ],
)
def image_metrics_node(
    orig_img: np.ndarray, comp_img: np.ndarray
) -> tuple[float, float, float]:
    assert orig_img.shape == comp_img.shape, (
        "Images must have same dimensions and color depth"
    )

    # If an image is not grayscale, convert to YCrCb and compute metrics
    # on luma channel only
    c = get_h_w_c(orig_img)[2]
    if c > 1:
        # One contiguous copy of each luma plane, instead of one at every use.
        orig_img = np.ascontiguousarray(
            cvt_color(orig_img, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        )
        comp_img = np.ascontiguousarray(
            cvt_color(comp_img, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        )

    mse = mean(binary(comp_img, orig_img, 2))
    psnr = math.inf if mse == 0 else 10 * math.log10(1 / float(mse))
    ssim = calculate_ssim(comp_img, orig_img)

    return (float(round(mse, 6)), round(psnr, 6), round(ssim, 6))
