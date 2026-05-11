import os
import sys
import shutil
import cv2
import numpy as np
import json
import argparse
import tempfile
from datetime import datetime

# Force UTF-8 output on Windows to handle Unicode characters (e.g. ✓) in dependencies.
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import torch

from notebook.utils import setup_sam_3d_body
from tools.vis_utils import visualize_sample_together
from huggingface_hub import login
from dotenv import load_dotenv


# Load environment variables and login to Hugging Face.
load_dotenv()
hf_token = os.getenv("HF_TOKEN")
if not hf_token:
    raise ValueError("Missing HF_TOKEN environment variable. Set it in your .env file.")
login(token=hf_token)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_bool(value: str) -> bool:
    """Accept on/yes → True, off/no → False (case-insensitive)."""
    lower = value.strip().lower()
    if lower in ("on", "yes"):
        return True
    if lower in ("off", "no"):
        return False
    raise argparse.ArgumentTypeError(
        f"Invalid boolean value '{value}'. Use: on, off, yes, no"
    )


def get_skeleton_data(sam_3d_model, outputs: list) -> dict:
    """Extract skeleton data from the first detected person's output."""
    output = outputs[0]
    skeleton = {
        "joint_positions": output.get("pred_joint_coords", None),
        "joint_rotations": output.get("pred_global_rots", None),
        "pose_params": output.get("body_pose_params", None),
        "shape_params": output.get("shape_params", None),
        "scale_params": output.get("scale_params", None),
        "hand_pose": output.get("hand_pose_params", None),
        "global_rot": output.get("global_rot", None),
        "expr_params": output.get("expr_params", None),
        "camera": output.get("pred_cam_t", None),
        "focal_length": output.get("focal_length", None),
    }
    try:
        if hasattr(sam_3d_model, "mhr_head") and hasattr(sam_3d_model.mhr_head, "mhr"):
            mhr = sam_3d_model.mhr_head.mhr
            if hasattr(mhr, "character_torch") and hasattr(mhr.character_torch, "skeleton"):
                skeleton_obj = mhr.character_torch.skeleton
                if hasattr(skeleton_obj, "joint_parents"):
                    parent_tensor = skeleton_obj.joint_parents
                    if isinstance(parent_tensor, torch.Tensor):
                        skeleton["joint_parents"] = parent_tensor.cpu().numpy()
    except Exception as e:
        print(f"Warning: Failed to extract joint parent hierarchy: {e}")
    return skeleton


def save_skeleton(skeleton: dict, output_path: str) -> None:
    """Serialize skeleton dict (tensors/arrays → lists) and write to JSON."""
    json_data = {}
    for key, value in skeleton.items():
        if value is None:
            json_data[key] = None
        elif isinstance(value, torch.Tensor):
            json_data[key] = value.cpu().numpy().tolist()
        elif isinstance(value, np.ndarray):
            json_data[key] = value.tolist()
        elif isinstance(value, (np.float32, np.float64)):
            json_data[key] = float(value)
        else:
            json_data[key] = value
    with open(output_path, "w") as f:
        json.dump(json_data, f, indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="BodyMimic SAM-3D-Body: estimate 3D body from images or video."
    )
    parser.add_argument("--input", "-i", type=str, required=True,
                        help="Path to an image file, a folder of images, or a video file.")
    parser.add_argument("--output_folder", "-o", type=str, required=True,
                        help="Root folder where all outputs will be stored.")
    parser.add_argument("--start_frame", type=int, default=None,
                        help="First frame to process (0-based, inclusive). Default: first frame.")
    parser.add_argument("--end_frame", type=int, default=None,
                        help="Last frame to process (0-based, inclusive). Default: last frame.")
    parser.add_argument("--output_json", type=parse_bool, default=True,
                        metavar="on|off|yes|no",
                        help="Save skeleton JSON files. Default: on.")
    parser.add_argument("--json_name", type=str, default="skeleton",
                        help="JSON filename without extension. Default: skeleton.")
    parser.add_argument("--output_images", type=parse_bool, default=False,
                        metavar="on|off|yes|no",
                        help="Save rendered output images. Default: off.")
    parser.add_argument("--images_name", type=str, default="results",
                        help="Image filename without extension. Default: results.")
    parser.add_argument("--output_video", type=parse_bool, default=True,
                        metavar="on|off|yes|no",
                        help="Save output video (only when multiple frames). Default: on.")
    parser.add_argument("--video_name", type=str, default="results",
                        help="Video filename without extension. Default: results.")
    args = parser.parse_args()

    t0 = datetime.now()

    # ------------------------------------------------------------------
    # Input collection
    # ------------------------------------------------------------------
    input_path = args.input
    if not os.path.exists(input_path):
        raise ValueError(f"Input path does not exist: {input_path}")

    temp_dir = None
    is_video_input = input_path.lower().endswith((".mp4", ".avi", ".mov"))

    if is_video_input:
        if not os.path.isfile(input_path):
            raise ValueError(f"Input video file does not exist: {input_path}")
        temp_dir = tempfile.mkdtemp()
        cap = cv2.VideoCapture(input_path)
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_path = os.path.join(temp_dir, f"frame_{frame_idx:05d}.png")
            cv2.imwrite(frame_path, frame)
            frame_idx += 1
        cap.release()
        print(f"Extracted {frame_idx} frames from video to: {temp_dir}")
        scan_dir = temp_dir
    elif os.path.isfile(input_path):
        scan_dir = None
    else:
        scan_dir = input_path

    # Build full sorted list with original 0-based indices
    if scan_dir is not None:
        all_files = sorted(
            os.path.join(scan_dir, f)
            for f in os.listdir(scan_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        )
    else:
        all_files = [input_path]

    if not all_files:
        raise ValueError("No image files found in the specified input.")

    # Apply start_frame / end_frame (0-based, inclusive)
    start = args.start_frame if args.start_frame is not None else 0
    end = args.end_frame if args.end_frame is not None else len(all_files) - 1
    start = max(0, start)
    end = min(len(all_files) - 1, end)

    # Each entry: (original_frame_idx, file_path)
    selected = [(idx, all_files[idx]) for idx in range(start, end + 1)]

    if not selected:
        raise ValueError(
            f"No frames in range [{start}, {end}] for input with {len(all_files)} file(s)."
        )

    print(f"Frames to process: {len(selected)} (indices {start}-{end})")

    # ------------------------------------------------------------------
    # Determine which outputs are active
    # ------------------------------------------------------------------
    do_json = args.output_json
    do_images = args.output_images
    do_video = args.output_video and len(selected) > 1
    need_render = do_images or do_video

    # ------------------------------------------------------------------
    # Output directories
    # ------------------------------------------------------------------
    out_root = args.output_folder
    out_json_dir = os.path.join(out_root, "json")
    out_frames_dir = os.path.join(out_root, "frames")
    out_video_dir = os.path.join(out_root, "video")

    if do_json:
        os.makedirs(out_json_dir, exist_ok=True)
    if do_images:
        os.makedirs(out_frames_dir, exist_ok=True)
    if do_video:
        os.makedirs(out_video_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------
    estimator = setup_sam_3d_body(hf_repo_id="facebook/sam-3d-body-dinov3")

    # ------------------------------------------------------------------
    # Video writer (lazy-init on first frame)
    # ------------------------------------------------------------------
    video_writer = None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_video_path = os.path.join(out_video_dir, f"{args.video_name}.mp4")

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    for orig_idx, file_path in selected:
        suffix = f"{orig_idx:05d}"
        current_i = orig_idx - start + 1
        total_i = end - start + 1
        print(f"[{suffix}] Processing: {file_path} ({current_i}/{total_i})")

        img_bgr = cv2.imread(file_path)
        if img_bgr is None:
            print(f"  Skipping unreadable file: {file_path}")
            continue

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        outputs = estimator.process_one_image(img_rgb)

        # --- JSON ---
        if do_json:
            if outputs:
                skeleton = get_skeleton_data(estimator.model, outputs)
                json_path = os.path.join(out_json_dir, f"{args.json_name}_{suffix}.json")
                save_skeleton(skeleton, json_path)
                print(f"  Saved JSON: {json_path}")
            else:
                print(f"  No detections — JSON skipped for frame {suffix}")

        # --- Render ---
        if need_render:
            rend_img = visualize_sample_together(img_bgr, outputs, estimator.faces)

            if do_images:
                img_path = os.path.join(out_frames_dir, f"{args.images_name}_{suffix}.png")
                cv2.imwrite(img_path, rend_img.astype(np.uint8))
                print(f"  Saved image: {img_path}")

            if do_video:
                if video_writer is None:
                    h, w = rend_img.shape[:2]
                    print(f"  Initializing video writer: {w}x{h} → {out_video_path}")
                    video_writer = cv2.VideoWriter(out_video_path, fourcc, 30, (w, h))
                video_writer.write(rend_img.astype(np.uint8))

        if not outputs:
            print(f"  No people detected in frame {suffix}")

    # ------------------------------------------------------------------
    # Finalize
    # ------------------------------------------------------------------
    if video_writer is not None:
        video_writer.release()
        print(f"Saved video: {out_video_path}")

    if temp_dir and os.path.isdir(temp_dir):
        shutil.rmtree(temp_dir)
        print(f"Cleaned up temp directory: {temp_dir}")

    t1 = datetime.now()
    print(f"Done. Total time: {t1 - t0}")


if __name__ == "__main__":
    main()
