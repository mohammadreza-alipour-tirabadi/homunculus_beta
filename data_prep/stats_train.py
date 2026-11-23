
import numpy as np
from pathlib import Path
from tqdm.notebook import tqdm


def calculate_obs_stats(
    data_dir,
    save_path,
    obs_key,
    pattern="*.npy",
    batch_size=1000,
    epsilon=1e-8
):
    """
    Calculate global channel-wise mean and std.

    Expected observation shape: (T, C, H, W)

    Aggregation:
        Mean/std over T, H, W
        Preserve C

    Output:
        mean: (3,)
        std:  (3,)
    """

    data_dir = Path(data_dir)
    save_path = Path(save_path)

    files = sorted(data_dir.glob(pattern))

    if not files:
        raise FileNotFoundError(f"No .npy files found in {data_dir}")

    count = 0
    mean = None
    M2 = None
    channels = None

    for file in tqdm(files, desc="Processing files"):

        # Load the dictionary
        episode_dict = np.load(file, allow_pickle=True).item()

        if obs_key not in episode_dict:
            raise KeyError(
                f"Key '{obs_key}' not found in {file}. "
                f"Available keys: {list(episode_dict.keys())}"
            )

        observations = np.asarray(episode_dict[obs_key])/255

        if observations.dtype == object:
            observations = np.stack(observations)

        # Expected shape: (T, C, H, W)
        if observations.ndim != 4:
            raise ValueError(
                f"Expected (T,C,H,W), got {observations.shape} "
                f"in {file}"
            )

        if channels is None:
            channels = observations.shape[1]

            if channels != 3:
                raise ValueError(
                    f"Expected 3 RGB channels, got {channels}. "
                    f"Observation shape: {observations.shape}"
                )

            mean = np.zeros(channels, dtype=np.float64)
            M2 = np.zeros(channels, dtype=np.float64)

        elif observations.shape[1] != channels:
            raise ValueError("Inconsistent channel count.")

        # Process batches along T
        for start in range(0, observations.shape[0], batch_size):

            batch = np.asarray(
                observations[start:start + batch_size],
                dtype=np.float64
            )

            # Batch shape: (T, C, H, W)

            # Number of pixel samples per channel
            n = batch.shape[0] * batch.shape[2] * batch.shape[3]

            if n == 0:
                continue

            # Calculate channel-wise batch mean
            # Result shape: (C,)
            batch_mean = batch.mean(axis=(0, 2, 3))

            # Calculate channel-wise sum of squared deviations
            batch_M2 = np.sum(
                (batch - batch_mean[None, :, None, None]) ** 2,
                axis=(0, 2, 3)
            )

            if count == 0:
                mean = batch_mean
                M2 = batch_M2
                count = n

            else:
                # Merge running statistics using Welford's algorithm
                delta = batch_mean - mean
                total = count + n

                M2 += (
                    batch_M2
                    + delta**2 * count * n / total
                )

                mean += delta * n / total
                count = total

        del episode_dict, observations

    if count == 0:
        raise ValueError("No observations found.")

    # Population standard deviation
    variance = M2 / count
    std = np.maximum(np.sqrt(variance), epsilon)

    mean = mean.astype(np.float32)
    std = std.astype(np.float32)

    # Save statistics
    save_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        save_path,
        mean=mean,
        std=std,
        count=count
    )

    print("\n========== RESULTS ==========")
    print(f"Files processed: {len(files)}")
    print(f"Total pixel samples per channel: {count}")
    print(f"Mean: {mean}")
    print(f"Std:  {std}")
    print(f"Mean shape: {mean.shape}")
    print(f"Std shape: {std.shape}")
    print(f"Saved to: {save_path}")
    print("=============================")

    return mean, std


data_dir = "C:/Users/moham/Desktop/QM/dataset/bossfight-1M_E/bossfight/"
save_path = "./bossfight_stats_train.npz"


mean, std = calculate_obs_stats(
    data_dir=data_dir,
    save_path=save_path,
    obs_key="observations",
    batch_size=10000
)