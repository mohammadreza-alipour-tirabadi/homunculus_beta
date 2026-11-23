
import re
import csv
import shutil
from pathlib import Path
from collections import Counter


def split_last_seeds(
    source_dir,
    eval_dir,
    num_eval_seeds=20,
    dry_run=True
):
    """
    Split episodes by Procgen level seed.

    Filename format:
        timestamp_index_length_level_return.npy

    Selects the largest `num_eval_seeds` distinct level IDs
    and moves ALL episodes belonging to those levels.

    dry_run=True: Only previews the split.
    dry_run=False: Actually moves the files.
    """

    source_dir = Path(source_dir)
    eval_dir = Path(eval_dir)

    if not source_dir.is_dir():
        raise FileNotFoundError(source_dir)

    if source_dir.resolve() == eval_dir.resolve():
        raise ValueError("Source and evaluation folders must differ.")

    # Parse the level field from filenames
    pattern = re.compile(
        r"^(.+)_(\d+)_(\d+)_(-?\d+)_(-?\d+(?:\.\d+)?)$"
    )

    files = list(source_dir.glob("*.npy"))

    if not files:
        raise FileNotFoundError("No .npy files found.")

    seed_to_files = {}
    invalid_files = []

    for file in files:

        match = pattern.match(file.stem)

        if match is None:
            invalid_files.append(file.name)
            continue

        level_seed = int(match.group(4))

        seed_to_files.setdefault(level_seed, []).append(file)

    if len(seed_to_files) < num_eval_seeds:
        raise ValueError(
            f"Only {len(seed_to_files)} distinct seeds found, "
            f"but {num_eval_seeds} requested."
        )

    # Select the largest distinct level seeds
    all_seeds = sorted(seed_to_files.keys())

    eval_seeds = all_seeds[-num_eval_seeds:]

    train_seeds = all_seeds[:-num_eval_seeds]

    eval_files = [
        file
        for seed in eval_seeds
        for file in seed_to_files[seed]
    ]

    train_files = [
        file
        for seed in train_seeds
        for file in seed_to_files[seed]
    ]

    # Summary
    print("=" * 55)
    print("DATASET SPLIT SUMMARY")
    print("=" * 55)

    print(f"Total files: {len(files)}")
    print(f"Valid files: {len(files) - len(invalid_files)}")
    print(f"Invalid filenames: {len(invalid_files)}")

    print(f"\nTraining seeds ({len(train_seeds)}):")
    print(train_seeds)

    print(f"\nEvaluation seeds ({len(eval_seeds)}):")
    print(eval_seeds)

    print(f"\nTraining episodes: {len(train_files)}")
    print(f"Evaluation episodes: {len(eval_files)}")

    print("\nEpisodes per evaluation seed:")

    for seed in eval_seeds:
        print(f"Seed {seed}: {len(seed_to_files[seed])} episodes")

    if invalid_files:
        print("\nWARNING: Invalid filenames:")
        for name in invalid_files[:10]:
            print(name)

    # Preview only
    if dry_run:
        print("\nDRY RUN: No files have been moved.")
        print("Set dry_run=False to perform the split.")
        return train_seeds, eval_seeds

    # Prevent accidental overwrites
    eval_dir.mkdir(parents=True, exist_ok=True)

    conflicts = [
        file.name for file in eval_files
        if (eval_dir / file.name).exists()
    ]

    if conflicts:
        raise FileExistsError(
            f"{len(conflicts)} destination filename conflicts. "
            f"Example: {conflicts[:5]}"
        )

    # Move evaluation episodes
    for file in eval_files:
        shutil.move(str(file), str(eval_dir / file.name))

    # Save manifest
    manifest_path = eval_dir / "evaluation_manifest.csv"

    with open(manifest_path, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow(["filename", "level_seed"])

        for seed in eval_seeds:
            for file in seed_to_files[seed]:
                writer.writerow([file.name, seed])

    print("\n" + "=" * 55)
    print("SPLIT COMPLETED")
    print("=" * 55)
    print(f"Moved episodes: {len(eval_files)}")
    print(f"Evaluation directory: {eval_dir}")
    print(f"Manifest: {manifest_path}")

    return train_seeds, eval_seeds
train_seeds, eval_seeds = split_last_seeds(
    source_dir=r"C:/Users/moham/Desktop/QM/dataset/bossfight-1M_E/bossfight/",
    eval_dir=r"C:/Users/moham/Desktop/QM/dataset/bossfight-1M_E/eval/",
    num_eval_seeds=20,
    dry_run=False
)