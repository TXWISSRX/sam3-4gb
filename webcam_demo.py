"""
SAM3 Real-Time Webcam Demo
--------------------------
Controls:
  Enter      — apply the typed text prompt
  c          — clear prompt (show all segments)
  +/-        — raise/lower confidence threshold
  f          — toggle float16 (saves VRAM)
  q / Esc    — quit
"""

import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

# ── colour palette for masks (BGR) ─────────────────────────────────────────
COLOURS = [
    (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
    (207, 210, 49), (72, 249, 10), (146, 204, 23), (61, 219, 134),
    (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255),
    (52, 69, 147), (100, 115, 255), (0, 24, 236), (132, 56, 255),
    (82, 0, 133), (203, 56, 255), (255, 149, 200), (255, 55, 199),
]

ALPHA = 0.45  # mask overlay opacity


def overlay_masks(frame_bgr, masks, boxes, scores, colours=COLOURS):
    """Draw filled masks + bounding boxes onto frame (in-place copy)."""
    vis = frame_bgr.copy()
    for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
        colour = colours[i % len(colours)]
        # mask: (H, W) bool tensor on GPU
        m = mask.squeeze().cpu().numpy().astype(bool)
        vis[m] = (
            (1 - ALPHA) * vis[m].astype(np.float32)
            + ALPHA * np.array(colour, dtype=np.float32)
        ).astype(np.uint8)
        # bounding box
        x0, y0, x1, y1 = box.int().tolist()
        cv2.rectangle(vis, (x0, y0), (x1, y1), colour, 2)
        cv2.putText(
            vis, f"{score:.2f}", (x0, max(y0 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2, cv2.LINE_AA,
        )
    return vis


def build_model(use_fp16: bool):
    print("Loading SAM3 image model from HuggingFace …")
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    dtype = torch.float16 if use_fp16 else torch.float32
    model = build_sam3_image_model(device="cuda", eval_mode=True)
    if use_fp16:
        model = model.half()
    processor = Sam3Processor(model, resolution=1008, device="cuda")
    return model, processor


def main():
    use_fp16 = True  # start with fp16 to save the 4 GB VRAM
    model, processor = build_model(use_fp16)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("ERROR: cannot open webcam (device 0)")

    # set a modest capture resolution so we don't blow memory
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    prompt = "person"           # default prompt
    thresh = 0.45
    typed_buf = ""              # accumulate keystrokes for prompt editing
    state = {}
    last_inference_t = 0.0
    fps_display = 0.0
    INFERENCE_INTERVAL = 0.15   # seconds between SAM3 calls (~6-7 FPS cap)

    print(f"\nDefault prompt: '{prompt}'  |  threshold: {thresh:.2f}")
    print("Type a new prompt in the OpenCV window, then press Enter.\n")

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        now = time.time()
        run_inference = (now - last_inference_t) >= INFERENCE_INTERVAL

        vis = frame_bgr.copy()

        if run_inference:
            t0 = time.time()
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)

            processor.confidence_threshold = thresh
            state = processor.set_image(pil_img)
            if prompt:
                state = processor.set_text_prompt(prompt=prompt, state=state)

            fps_display = 1.0 / max(time.time() - t0, 1e-6)
            last_inference_t = now

        # draw results from last inference if available
        if "masks" in state and state["masks"].shape[0] > 0:
            # rescale boxes/masks if frame size changed
            masks = state["masks"]   # (N, 1, H, W) bool
            boxes = state["boxes"]   # (N, 4) x0y0x1y1 in original res
            scores = state["scores"]

            # resize masks back to display frame size
            fh, fw = frame_bgr.shape[:2]
            orig_h = state.get("original_height", fh)
            orig_w = state.get("original_width", fw)

            if orig_h != fh or orig_w != fw:
                scale_x = fw / orig_w
                scale_y = fh / orig_h
                boxes_disp = boxes.clone()
                boxes_disp[:, [0, 2]] *= scale_x
                boxes_disp[:, [1, 3]] *= scale_y
                masks_np = masks.squeeze(1).cpu().numpy()  # (N, H, W)
                masks_resized = np.stack([
                    cv2.resize(m.astype(np.uint8), (fw, fh),
                               interpolation=cv2.INTER_NEAREST).astype(bool)
                    for m in masks_np
                ])
                masks_t = torch.from_numpy(masks_resized).unsqueeze(1)
                vis = overlay_masks(frame_bgr, masks_t, boxes_disp, scores)
            else:
                vis = overlay_masks(frame_bgr, masks, boxes, scores)

        # ── HUD ───────────────────────────────────────────────────────────
        hud_lines = [
            f"Prompt : {prompt or '(none)'}  |  typing: {typed_buf}",
            f"Thresh : {thresh:.2f}  [+/-]   FP16: {use_fp16} [f]",
            f"Objs   : {state.get('masks', torch.empty(0)).shape[0]}",
            f"SAM3 @ {fps_display:.1f} fps",
        ]
        for i, line in enumerate(hud_lines):
            cv2.putText(vis, line, (8, 22 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 0), 2, cv2.LINE_AA)

        cv2.imshow("SAM3 Realtime Webcam", vis)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:  # q or Esc
            break
        elif key == 13:  # Enter — apply typed buffer as new prompt
            if typed_buf:
                prompt = typed_buf
                typed_buf = ""
                print(f"Prompt set: '{prompt}'")
        elif key == ord('c'):
            prompt = ""
            typed_buf = ""
            print("Prompt cleared — showing all detected objects")
        elif key == ord('f'):
            use_fp16 = not use_fp16
            del model, processor
            torch.cuda.empty_cache()
            model, processor = build_model(use_fp16)
            print(f"FP16: {use_fp16}")
        elif key == ord('+') or key == ord('='):
            thresh = min(thresh + 0.05, 0.95)
            print(f"Threshold: {thresh:.2f}")
        elif key == ord('-'):
            thresh = max(thresh - 0.05, 0.05)
            print(f"Threshold: {thresh:.2f}")
        elif 32 <= key < 127:  # printable chars → accumulate prompt
            typed_buf += chr(key)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
