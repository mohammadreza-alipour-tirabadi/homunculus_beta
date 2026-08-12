import os
import numpy as np
from PIL import Image
from natsort import natsorted
# ------------------------- Configuration -------------------------
OUT_DIR="../..//data/framestack_maxpool8frame/"
TARGET_FRAMES=80000
ROOT_DIR="/vol/hd1/users/kherad/alipour/atari_v1/screens/mspacman/"                          # Stop after this many frames are saved

# Preprocessing parameters
CROP_HEIGHT = 175          # Crop top 175 rows (height of 210 -> keep 175)
RESIZE_SIZE = (160, 160)   # (width, height) after resize
FRAMES_PER_GROUP = 4       # Max pooling over 4 consecutive frames
ADDITIONAL_DROP = 280      # Frames to drop after the variable diff-based cut

# Region for the difference criterion (on the 160x160 resized frame)
DIFF_Y_SLICE = slice(90, 101)   # rows 92..99
DIFF_X_SLICE = slice(76, 84)    # cols 70..89
# ----------------------------------------------------------------

def load_and_preprocess_frame(image_path):
    """
    Load an image, crop (175,160), resize to (160,160).
    Returns a numpy array of shape (C, 160, 160), dtype uint8.
    """
    img = Image.open(image_path)
    # Convert to numpy: shape (H, W, C) or (H, W) if grayscale
    arr = np.array(img)
    if arr.ndim == 2:                      # grayscale -> add channel dimension
        arr = arr[..., None]
    # Transpose to channels-first: (C, H, W)
    arr = arr.transpose(2, 0, 1)           # now (C, 210, 160)

    # Crop top CROP_HEIGHT rows (keep full width)
    arr = arr[:, :CROP_HEIGHT, :]          # (C, 175, 160)

    # Resize: need HWC for PIL, resize, then back to CHW
    c, h, w = arr.shape
    arr_hwc = arr.transpose(1, 2, 0)       # (175, 160, C)
    img_resized = Image.fromarray(arr_hwc).resize(RESIZE_SIZE, Image.BILINEAR)
    arr_resized = np.array(img_resized)    # (160, 160, C)
    if arr_resized.ndim == 2:              # grayscale again
        arr_resized = arr_resized[..., None]
    return arr_resized.transpose(2, 0, 1)  # back to (C, 160, 160)

def apply_diff_criterion(frames):
    """
    Returns the index `mindex` such that frames[:mindex] should be dropped.
    Requires at least 6 frames. Returns None if not enough frames.
    """
    frames=frames
    if len(frames) < 6:
        return None
    diffs = []
    for i in range(7):
        patch_i = frames[i][2:3, DIFF_Y_SLICE, DIFF_X_SLICE].astype(np.float32)/255
        patch_j = frames[i+1][2:3, DIFF_Y_SLICE, DIFF_X_SLICE].astype(np.float32)/255
        patch_i[2:3]=0
        patch_i=((patch_i>0)*1.0)
        patch_j[2:3]=0
        patch_j=((patch_j>0)*1.0)
        diffs.append(np.mean(np.abs(patch_i - patch_j)))
    mindex = int(np.argmax(diffs)) + 1   # drop frames 0 .. mindex-1
    return mindex#,diffs

def process_episode(folder_path):
    """
    Process one episode folder.
    Returns a list of max-pooled frames (arrays (C, 160, 160)) ready to save.
    Returns [] if the episode is too short after drops.
    """
    # 1. Load and sort frames by filename (assumed temporal order)
    files = natsorted([
        f for f in os.listdir(folder_path)
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
    ])
    if not files:
        return []

    # 2. Load, crop, resize all frames -> list of (C, 160, 160) arrays
    frames = []
    for f in files:
        path = os.path.join(folder_path, f)
        frames.append(load_and_preprocess_frame(path))

    # 3. Apply difference criterion (drop a few initial frames)
    
    mindex = 0#apply_diff_criterion(frames)+1
    print(mindex)
    if mindex is None:
        return []          # not enough frames to apply the criterion
    frames = frames[mindex:]   # discard first `mindex` frames

    # 4. Drop an additional 280 frames
    total_drop = mindex + ADDITIONAL_DROP
    if total_drop + FRAMES_PER_GROUP > len(frames):
        return []          # not enough frames left
    frames = frames[ADDITIONAL_DROP:]   # drop 280 more after the variable cut

    # 5. Non-overlapping max pooling over groups of 4
    pooled = []
    for start in range(0, len(frames) - FRAMES_PER_GROUP + 1, FRAMES_PER_GROUP):
        group = frames[start:start+FRAMES_PER_GROUP]   # 4 x (C,160,160)
        stack = np.stack(group, axis=0)                # (4, C, 160, 160)
        max_frame = np.max(stack, axis=0)              # (C, 160, 160)
        pooled.append(max_frame.astype(np.uint8))
    return pooled

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Gather all episode folders (subdirectories of ROOT_DIR)
    episode_dirs = sorted([
        os.path.join(ROOT_DIR, d) for d in os.listdir(ROOT_DIR)
        if os.path.isdir(os.path.join(ROOT_DIR, d))
    ])

    global_counter = 0
    for ep_dir in episode_dirs:
        if global_counter >= TARGET_FRAMES:
            break

        print(f"Processing {ep_dir} ...")
        pooled_frames = process_episode(ep_dir)

        for frame in pooled_frames:
            if global_counter >= TARGET_FRAMES:
                break

            # Convert back to HWC for saving (PIL expects H,W,C)
            if frame.shape[0] == 1:          # grayscale
                img_arr = frame[0]           # (160,160)
                mode = 'L'
            else:                            # color (C=3)
                img_arr = frame.transpose(1, 2, 0)   # (160,160,3)
                mode = 'RGB'

            img = Image.fromarray(img_arr, mode=mode)
            out_name = f"frame_{global_counter:06d}"+ep_dir[-5:].replace("/","")+".png"
            img.save(os.path.join(OUT_DIR, out_name))
            global_counter += 1

    print(f"Done. Saved {global_counter} frames to {OUT_DIR}")


if __name__ == "__main__":
    main()