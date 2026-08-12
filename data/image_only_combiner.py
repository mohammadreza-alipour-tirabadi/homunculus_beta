import os
import shutil

def dump_frames(
    source_root,
    output_dir,
    max_frames=3000,
    extensions=(".jpg", ".png", ".jpeg")
):
    os.makedirs(output_dir, exist_ok=True)

    copied = 0

    for root, _, files in os.walk(source_root):
        files = sorted(files)
        for fname in files:
            if fname.lower().endswith(extensions):
                src_path = os.path.join(root, fname)

                # Avoid filename collisions
                new_name = f"{copied:06d}_{fname}"
                dst_path = os.path.join(output_dir, new_name)

                shutil.copy2(src_path, dst_path)
                copied += 1

                if copied >= max_frames:
                    print(f"Reached {max_frames} frames. Stopping.")
                    return

    print(f"Copied {copied} frames total.")
dump_frames(
    source_root="../../data/mspacman/atari_v1/screens/mspacman/",
    output_dir="../../data/mspacman/atari_v1/Random_frames",
    max_frames=6000