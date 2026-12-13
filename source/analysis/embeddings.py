"""Extract features with a single checkpoint so all samples share one feature space."""

import hydra
import numpy as np
import torch
from torch.utils.data import DataLoader

from source.dataset.components.images import CSVImages
from source.engine.checkpoint import load_weights


@torch.inference_mode()
def extract(cfg, records):
    model = hydra.utils.instantiate(cfg.model).eval()
    load_weights(model, cfg.ckpt_path)
    head = next(
        (m for m in reversed(list(model.modules())) if isinstance(m, torch.nn.Linear)), None
    )
    if head is None:
        raise ValueError("Expected a linear classifier; adapt extract() for your architecture")
    features = []
    handle = head.register_forward_pre_hook(
        lambda _, args: features.append(args[0].flatten(1).clone())
    )
    try:
        rows = {i: {**row, "sample_id": i} for i, row in records.items()}
        dataset = CSVImages(
            rows,
            cfg.data.input_type,
            cfg.data.image_size,
            predict=True,
            transforms=cfg.data.transforms,
        )
        for inputs in DataLoader(dataset, batch_size=cfg.data.batch_size):
            model(inputs)
    finally:
        handle.remove()
    return torch.cat(features).numpy()


def project(features, method, seed):
    if len(features) < 3:
        raise ValueError("At least three samples are required for a projection")
    if method == "pca":
        centered = features - features.mean(axis=0)
        return centered @ np.linalg.svd(centered, full_matrices=False)[2][:2].T
    if method == "tsne":
        from sklearn.manifold import TSNE

        return TSNE(random_state=seed, perplexity=min(30, len(features) - 1)).fit_transform(
            features
        )
    if method == "umap":
        from umap import UMAP

        return UMAP(
            random_state=seed, n_neighbors=min(15, len(features) - 1), init="random"
        ).fit_transform(features)
    raise ValueError("Choose method=pca, tsne or umap")


def mark_neighbors(records, features, threshold, cross_fold):
    """Flag nearest cosine matches without allocating the full pairwise matrix."""
    ids = list(records)
    folds = (
        torch.tensor(np.unique([str(r["fold"]) for r in records.values()], return_inverse=True)[1])
        if cross_fold
        else None
    )
    vectors = torch.nn.functional.normalize(torch.as_tensor(features).float())
    flagged = set()
    for start in range(0, len(ids), 256):
        chunk = vectors[start : start + 256]
        scores = chunk @ vectors.T
        if cross_fold:
            scores.masked_fill_(
                folds[start : start + len(chunk), None] == folds[None, :], -torch.inf
            )
        else:
            scores[:, start:].fill_diagonal_(-torch.inf)
        values, matches = scores.max(dim=1)
        for offset in torch.where(values >= threshold)[0].tolist():
            idx, other = ids[start + offset], ids[matches[offset].item()]
            records[idx]["nearest_id"] = other
            records[idx]["similarity"] = min(1.0, values[offset].item())
            flagged.add(idx)
    return flagged
