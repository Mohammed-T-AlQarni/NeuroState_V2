"""Patient scores from windows: mean of window probabilities, or gated attention over window embeddings.

    score = pool(window_logits, mode="mean")                      # one probability per patient
    score = pool(window_embeddings, mode="attention", attn=attn)  # attn: AttentionPool, trained with the network

Gated attention: Ilse, Tomczak & Welling (2018), "Attention-based deep multiple instance learning", eq. 9:
    a_k = softmax_k( w^T (tanh(V h_k) * sigmoid(U h_k)) ),   z = sum_k a_k h_k,   logits = classifier(z)
"""
import torch
import torch.nn as nn


class AttentionPool(nn.Module):
    """Gated attention over one patient's (or a bag's) window embeddings -> patient logits."""

    def __init__(self, dim, hidden=128, n_classes=2, dropout=0.0):
        super().__init__()
        self.V = nn.Linear(dim, hidden)
        self.U = nn.Linear(dim, hidden)
        self.w = nn.Linear(hidden, 1)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(dim, n_classes)

    def weights(self, h, mask=None):
        """h: [bags, K, dim] (mask: [bags, K] bool, True = real window) -> attention weights [bags, K]."""
        s = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)
        if mask is not None:
            s = s.masked_fill(~mask, float("-inf"))
        return torch.softmax(s, dim=1)

    def forward(self, h, mask=None):
        """h: [K, dim] (one bag) or [bags, K, dim] -> logits [n_classes] or [bags, n_classes]."""
        single = h.dim() == 2
        if single:
            h = h.unsqueeze(0)
        a = self.weights(h, mask)
        z = torch.einsum("bk,bkd->bd", a, h)
        out = self.classifier(self.drop(z))
        return out[0] if single else out


def pool(window_out, mode="mean", attn=None, mask=None):
    """Patient probability of class 1 (epilepsy).

    mode="mean":      window_out = window logits [K, 2] (or [bags, K, 2]); mean of the window softmax probabilities.
    mode="attention": window_out = window embeddings [K, dim] (or [bags, K, dim]); attn = the trained AttentionPool.
    """
    if mode == "mean":
        p = torch.softmax(window_out, dim=-1)[..., 1]
        if mask is None:
            return p.mean(dim=-1)
        m = mask.to(p.dtype)
        return (p * m).sum(-1) / m.sum(-1)
    if mode == "attention":
        if attn is None:
            raise ValueError("attention pooling needs the trained AttentionPool (attn=...)")
        return torch.softmax(attn(window_out, mask), dim=-1)[..., 1]
    raise ValueError(f"mode must be 'mean' or 'attention', got {mode!r}")
