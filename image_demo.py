"""
SAM3 Static Image Demo
Usage:
  python image_demo.py <image_path> [--prompt "text"] [--out output.jpg]
"""

import argparse
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image

COLOURS = [
    (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
    (207, 210, 49), (72, 249, 10), (146, 204, 23), (61, 219, 134),
    (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255),
    (52, 69, 147), (100, 115, 255), (0, 24, 236), (132, 56, 255),
    (82, 0, 133), (203, 56, 255), (255, 149, 200), (255, 55, 199),
]
ALPHA = 0.45


def overlay_masks(frame_bgr, masks, boxes, scores):
    vis = frame_bgr.copy()
    for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
        colour = COLOURS[i % len(COLOURS)]
        m = mask.squeeze().cpu().numpy().astype(bool)
        # resize mask to match display image if needed
        if m.shape != (vis.shape[0], vis.shape[1]):
            m = cv2.resize(m.astype(np.uint8), (vis.shape[1], vis.shape[0]),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
        vis[m] = (
            (1 - ALPHA) * vis[m].astype(np.float32)
            + ALPHA * np.array(colour, dtype=np.float32)
        ).astype(np.uint8)
        x0, y0, x1, y1 = box.int().tolist()
        cv2.rectangle(vis, (x0, y0), (x1, y1), colour, 3)
        label = f"{score:.2f}"
        cv2.putText(vis, label, (x0, max(y0 - 8, 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)
    return vis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("--prompt", default="laptop . box . mouse . bag", help="Text prompt")
    parser.add_argument("--out", default="sam3_result.jpg", help="Output image path")
    parser.add_argument("--thresh", type=float, default=0.35)
    parser.add_argument("--max-size", type=int, default=900, help="Max width/height for saved result (0 = no resize)")
    args = parser.parse_args()

    print(f"Loading image: {args.image}")
    pil_img = Image.open(args.image).convert("RGB")
    print(f"Image size: {pil_img.size}")

    print("Loading SAM3 model (downloads checkpoint on first run ~3.5 GB)…")
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    # Build model with BF16 params from the start (avoids 6.9 GB peak RAM of FP32→BF16 conversion).
    # set_default_dtype makes all un-typed float params BF16; load_state_dict converts FP32→BF16 on copy.
    torch.set_default_dtype(torch.bfloat16)
    model = build_sam3_image_model(device="cpu", eval_mode=True)
    torch.set_default_dtype(torch.float32)
    model = model.cuda()

    # Global patch: cast float32 inputs to model dtype at F.linear and F.conv2d boundaries.
    # SAM3 has many hardcoded float32 tensor creations; this catches all of them with minimal overhead.
    import torch.nn.functional as F_orig
    _orig_linear = F_orig.linear
    _orig_conv2d = F_orig.conv2d
    _orig_layer_norm = F_orig.layer_norm

    def _auto_cast_linear(input, weight, bias=None):
        if input.is_floating_point() and input.dtype != weight.dtype:
            input = input.to(weight.dtype)
        return _orig_linear(input, weight, bias)

    def _auto_cast_conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if input.is_floating_point() and input.dtype != weight.dtype:
            input = input.to(weight.dtype)
        return _orig_conv2d(input, weight, bias, stride, padding, dilation, groups)

    def _auto_cast_layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
        if weight is not None and input.is_floating_point() and input.dtype != weight.dtype:
            input = input.to(weight.dtype)
        return _orig_layer_norm(input, normalized_shape, weight, bias, eps)

    F_orig.linear = _auto_cast_linear
    F_orig.conv2d = _auto_cast_conv2d
    F_orig.layer_norm = _auto_cast_layer_norm

    processor = Sam3Processor(model, resolution=1008, device="cuda")
    # Patch transform to bfloat16 to match model weights
    from torchvision.transforms import v2 as T
    processor.transform = T.Compose([
        T.ToDtype(torch.uint8, scale=True),
        T.Resize(size=(1008, 1008)),
        T.ToDtype(torch.bfloat16, scale=True),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    processor.confidence_threshold = args.thresh
    print("Model loaded.")

    print(f"Running inference with prompt: '{args.prompt}'")
    state = processor.set_image(pil_img)
    state = processor.set_text_prompt(prompt=args.prompt, state=state)

    n = state["masks"].shape[0] if "masks" in state else 0
    print(f"Detected {n} object(s)")

    # draw on original image
    frame_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    if n > 0:
        vis = overlay_masks(frame_bgr, state["masks"], state["boxes"], state["scores"])
    else:
        vis = frame_bgr
        print("No objects detected — try lowering --thresh or changing --prompt")

    # label
    cv2.putText(vis, f"Prompt: {args.prompt}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 230, 0), 2, cv2.LINE_AA)
    cv2.putText(vis, f"Objects: {n}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 230, 0), 2, cv2.LINE_AA)

    # Optionally downscale for display/save
    if args.max_size > 0:
        h, w = vis.shape[:2]
        scale = min(args.max_size / max(h, w), 1.0)
        if scale < 1.0:
            vis = cv2.resize(vis, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    cv2.imwrite(args.out, vis)
    print(f"Result saved to: {args.out}")

    # show if display available
    display = os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    if display:
        try:
            cv2.imshow("SAM3 Result", vis)
            print("Press any key to close…")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    main()
