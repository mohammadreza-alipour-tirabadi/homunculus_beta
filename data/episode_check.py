import os
import glob
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader

# ------------------------------------------------------------
# 1. Dataset that returns colour histograms (CPU-side)
# ------------------------------------------------------------
class HistogramDataset(Dataset):
    def __init__(self, image_paths, bins=256):
        self.image_paths = image_paths
        self.bins = bins

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        try:
            img = Image.open(path).convert('RGB')
            # Compute 3D colour histogram (fast)
            hist = []
            for channel in range(3):
                ch_hist = np.histogram(img.getchannel(channel), bins=self.bins, range=(0,256))[0]
                hist.append(ch_hist)
            hist = np.concatenate(hist).astype(np.float32)
            # Normalise to unit length (for cosine similarity later)
            norm = np.linalg.norm(hist)
            if norm > 1e-6:
                hist = hist / norm
            return torch.from_numpy(hist), path, idx
        except:
            # Return zero vector for corrupted images
            return torch.zeros(3 * self.bins), path, idx

def get_all_images(root_dir, extensions=('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(root_dir, f'**/*{ext}'), recursive=True))
        image_paths.extend(glob.glob(os.path.join(root_dir, f'**/*{ext.upper()}'), recursive=True))
    return sorted(set(image_paths))

# ------------------------------------------------------------
# 2. Cosine similarity on GPU
# ------------------------------------------------------------
def cosine_similarity_matrix(A, B):
    """A: (n, d), B: (m, d) -> (n, m) cosine similarity"""
    # A and B are already normalised
    return A @ B.T   # because ||A_i|| = ||B_j|| = 1

# ------------------------------------------------------------
# 3. Main chunked processor (GPU accelerated)
# ------------------------------------------------------------
def compute_similarity_classical(root_dir, reference_set, 
                                 similarity_metric='cosine',
                                 batch_size=4096, chunk_rows=50000,
                                 output_csv='classical_similarity.csv'):
    """
    reference_set : directory or list of image paths.
    similarity_metric: 'cosine' or 'euclidean' (euclidean converted to similarity)
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device} (for matrix multiplication)")

    # ---------- Reference images ----------
    if isinstance(reference_set, str) and os.path.isdir(reference_set):
        ref_paths = get_all_images(reference_set)
    else:
        ref_paths = reference_set
    print(f"Reference images: {len(ref_paths)}")
    if len(ref_paths) == 0:
        raise ValueError("No reference images found.")

    # Extract reference histograms
    ref_dataset = HistogramDataset(ref_paths)
    ref_loader = DataLoader(ref_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    ref_hist_list = []
    for hist_batch, _, _ in tqdm(ref_loader, desc="Reference histograms"):
        ref_hist_list.append(hist_batch)
    ref_hist = torch.cat(ref_hist_list, dim=0).to(device)  # (R, 768)
    print(f"Reference histograms shape: {ref_hist.shape}")

    # ---------- Target images ----------
    all_target_paths = get_all_images(root_dir)
    target_paths = [p for p in all_target_paths if p not in set(ref_paths)]
    print(f"Target images: {len(target_paths)}")

    target_dataset = HistogramDataset(target_paths)
    target_loader = DataLoader(target_dataset, batch_size=batch_size,
                               shuffle=False, num_workers=0)

    # Prepare CSV writing
    first_chunk = True
    buffer = []
    total_processed = 0
    ref_paths_set = set(ref_paths)

    # Progress bar
    pbar = tqdm(total=len(target_paths), desc="Target images")

    for hist_batch, path_batch, _ in target_loader:
        # Move histograms to GPU
        hist_batch = hist_batch.to(device)  # (B, 768)
        # Filter out zero vectors (failed images)
        valid_mask = hist_batch.norm(dim=1) > 1e-6
        if not valid_mask.any():
            pbar.update(len(path_batch))
            continue

        valid_hist = hist_batch[valid_mask]
        valid_paths = [path_batch[i] for i, m in enumerate(valid_mask) if m]

        # Compute similarity matrix with all references
        if similarity_metric == 'cosine':
            # histograms already normalised
            sim_matrix = cosine_similarity_matrix(valid_hist, ref_hist)  # (B_valid, R)
            agg_scores = sim_matrix.mean(dim=1)   # average similarity to all references
        elif similarity_metric == 'euclidean':
            # euclidean distance, convert to similarity (1 / (1 + distance))
            diff = valid_hist.unsqueeze(1) - ref_hist.unsqueeze(0)  # (B, R, 768)
            dist = torch.norm(diff, dim=2)  # (B, R)
            sim = 1 / (1 + dist)
            agg_scores = sim.mean(dim=1)
        else:
            raise ValueError("metric must be 'cosine' or 'euclidean'")

        # Collect results
        for path, score in zip(valid_paths, agg_scores.cpu().numpy()):
            exact = 1 if path in ref_paths_set else 0
            rel_path = os.path.relpath(path, root_dir)
            buffer.append({
                'relative_path': rel_path,
                'full_path': path,
                'aggregate_score': float(score),
                'exact_match': exact,
                'num_references': len(ref_paths)
            })

        total_processed += len(valid_paths)
        pbar.update(len(path_batch))

        # Flush buffer to CSV if needed
        if len(buffer) >= chunk_rows:
            df_chunk = pd.DataFrame(buffer)
            df_chunk.to_csv(output_csv, mode='a', header=first_chunk, index=False)
            first_chunk = False
            buffer = []
            # free GPU memory (optional)
            torch.cuda.empty_cache()

    # Write remaining
    if buffer:
        df_chunk = pd.DataFrame(buffer)
        df_chunk.to_csv(output_csv, mode='a', header=first_chunk, index=False)

    pbar.close()
    print(f"\nSaved results to {output_csv}")

    # Show top 10
    df = pd.read_csv(output_csv)
    df = df.sort_values('aggregate_score', ascending=False)
    print(f"\nTop 10 images (average {similarity_metric} similarity to references):")
    for i, row in df.head(10).iterrows():
        match_str = " [EXACT MATCH]" if row['exact_match'] else ""
        print(f"{i+1}. {row['relative_path']} - score: {row['aggregate_score']:.4f}{match_str}")
    return df

# =============================================
# CONFIGURATION
# =============================================
ROOT_DIR = "../../atari_v1/screens/mspacman/"
REFERENCE =  "../../atari_v1/screens/ref/" 
SIMILARITY_METRIC = "euclidean"   # or "euclidean"
BATCH_SIZE = 8192              # histograms are tiny (768 floats) → large batch possible
CHUNK_ROWS = 100000            # write every 100k rows
OUTPUT_CSV = "similarity_1.5M_classical.csv"

# Run it
result_df = compute_similarity_classical(
    root_dir=ROOT_DIR,
    reference_set=REFERENCE,
    similarity_metric=SIMILARITY_METRIC,
    batch_size=BATCH_SIZE,
    chunk_rows=CHUNK_ROWS,
    output_csv=OUTPUT_CSV
)