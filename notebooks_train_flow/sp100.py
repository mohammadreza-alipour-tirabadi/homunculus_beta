import torch
from torch.nn.utils.rnn import pad_sequence
def collate_fn(batch):
    # batch is a list of tuples: [(v1, v2, v3, ids), (v1, v2, v3, ids), ...]
    # Separate the four elements
    v1_list, v2_list, v3_list, input_ids_list = zip(*batch)

    # --- Handle the first three values ---
    # If they are tensors of the same shape, just stack them.
    # Here we assume v1, v2, v3 are either scalars or fixed-size tensors.
    v1 = torch.stack(v1_list) if isinstance(v1_list[0], torch.Tensor) else torch.tensor(v1_list)
    v2 = torch.stack(v2_list) if isinstance(v2_list[0], torch.Tensor) else torch.tensor(v2_list)
    v3 = torch.stack(v3_list) if isinstance(v3_list[0], torch.Tensor) else torch.tensor(v3_list)

    # --- Dynamic padding for input_ids ---
    # Convert to list of tensors if not already
    input_ids = list(input_ids_list)
    # Pad to the maximum length in this batch
    input_ids_padded = pad_sequence(input_ids, batch_first=True, padding_value=7)
    # Create attention mask: 1 for real tokens, 0 for padding
    attention_mask = (input_ids_padded != 7).long()

    # --- Create labels for causal LM ---
    # Labels = input_ids (the loss will be computed with the standard shift)
   

    # Return a dict (or tuple) with everything needed for the model
    return v1,v2,v3,input_ids_padded,attention_mask
import random
import numpy as np
def worker_init_fn1(worker_id):
    worker_info = torch.utils.data.get_worker_info()
    seed = worker_info.seed  # unique per worker, per epoch if using a base seed
    np.random.seed(seed % 2**32)
    random.seed(seed)