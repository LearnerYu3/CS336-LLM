import os
import numpy as np
import glob
import numpy.typing as npt
import torch


def memmap_val_iterator(dataset, batch_size, context_length, device: str):
    data_size = len(dataset)
    nb = (data_size - context_length - 1) // batch_size
    for b in range(nb):
        offset = b * batch_size
        x = np.empty((batch_size, context_length))
        y = np.empty((batch_size, context_length))
        for start in range(offset, offset + batch_size):
            seq = dataset[start:start + context_length + 1]
            x[start - offset] = seq[:-1]
            y[start - offset] = seq[1:]
        yield torch.tensor(x, dtype=torch.long, device=device), torch.tensor(y, dtype=torch.long, device=device)

def data_loader(dataset: npt.NDArray, batch_size, context_length, device: str):
    data_size = len(dataset)
    max_start = data_size - context_length - 1
    if max_start < 0:
        raise ValueError(
            f"Dataset too small: need at least {context_length + 1} tokens, got {data_size}"
        )

    starts = np.random.randint(0, max_start + 1, size=(batch_size,))

    inputs = np.empty((batch_size, context_length), dtype=dataset.dtype)
    targets = np.empty((batch_size, context_length), dtype=dataset.dtype)

    for i, start in enumerate(starts):
        seq = dataset[start:start + context_length + 1]
        inputs[i] = seq[:-1]
        targets[i] = seq[1:]

    return (
        torch.tensor(inputs, dtype=torch.long, device=device),
        torch.tensor(targets, dtype=torch.long, device=device)
    )

def get_memmap_dataset(path: str, dtype=np.int32):
    """
    use np.memmap to avoid loading all data into memory. suitable for larger than 10 GB data.
    """
    return np.memmap(path, dtype=dtype, mode="r") # 单列 token id 序列
