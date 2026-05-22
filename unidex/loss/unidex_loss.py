# coding: utf-8

import torch
from torch import nn
import torch.nn.functional as F

class TokenContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.2, use_cross_batch_negatives=False):
        super().__init__()
        self.temperature = temperature
        self.use_cross_batch_negatives = use_cross_batch_negatives

    def forward(self, tokens):
        """
        Args:
            tokens: (batch_size, k, hidden_dim)

        Returns:
            loss: scalar
        """
        batch_size, k, hidden_dim = tokens.shape
        tokens = F.normalize(tokens, p=2, dim=-1)
        anchors = tokens.reshape(-1, hidden_dim)  # (batch_size * k, hidden_dim)

        sim_matrix = torch.mm(anchors, anchors.t()) / self.temperature
        labels = torch.arange(batch_size * k, device=tokens.device)

        if self.use_cross_batch_negatives:
            loss = F.cross_entropy(sim_matrix, labels)
        else:
            mask = self._create_same_sequence_mask(batch_size, k, device=tokens.device)
            loss = self._masked_cross_entropy(sim_matrix, labels, mask)

        return loss

    def _create_same_sequence_mask(self, batch_size, k, device):
        mask = torch.zeros(batch_size * k, batch_size * k, dtype=torch.bool, device=device)
        for i in range(batch_size):
            s = i * k
            mask[s:s + k, s:s + k] = True
        return mask

    def _masked_cross_entropy(self, logits, targets, mask):
        masked_logits = logits.masked_fill(~mask, -65000)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        nll_loss = -log_probs[range(len(targets)), targets]
        return nll_loss.mean()


class CrossQueryContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07, normalize=True):
        super().__init__()
        self.temperature = temperature
        self.normalize = normalize
        self._cache_mask = None
        self._last_shape = None

    def forward(self, query_vectors):
        """
        Args:
            query_vectors: (batch_size, cls_num, embedding_dim)

        Returns:
            loss: scalar
        """
        if query_vectors.dim() != 3:
            raise ValueError(
                f"Expected 3-D input (batch, cls_num, embed_dim), got {query_vectors.dim()}-D"
            )

        batch_size, cls_num, embed_dim = query_vectors.shape
        current_shape = (batch_size, cls_num)

        if self.normalize:
            query_vectors = F.normalize(query_vectors, p=2, dim=-1)

        all_vectors = query_vectors.flatten(0, 1)       # (batch * cls_num, embed_dim)
        total = batch_size * cls_num

        sim_matrix = torch.matmul(all_vectors, all_vectors.T)  # (total, total)

        if self._cache_mask is not None and self._last_shape == current_shape:
            mask = self._cache_mask
        else:
            batch_mask = torch.eye(batch_size, device=query_vectors.device, dtype=torch.bool)
            batch_mask = batch_mask.unsqueeze(1).unsqueeze(3)
            batch_mask = batch_mask.expand(batch_size, cls_num, batch_size, cls_num)
            same_query_mask = batch_mask.reshape(total, total)
            diag_mask = torch.eye(total, device=query_vectors.device, dtype=torch.bool)
            mask = same_query_mask | diag_mask
            self._cache_mask = mask
            self._last_shape = current_shape

        cross_similarities = torch.masked_select(sim_matrix, ~mask)

        if cross_similarities.numel() == 0:
            return torch.tensor(0.0, device=query_vectors.device, requires_grad=True)

        return torch.mean(F.softplus(cross_similarities / self.temperature))


def listwise_l2_dist_with_mask(query_emb, doc_emb, query_mask):
    """
    Args:
        query_emb:  (B, Q, E)
        doc_emb:    (B, L, D, E)
        query_mask: (B, Q) — 1 for valid tokens, 0 for padding

    Returns:
        distances: (B, B*L, Q, D) — padding query positions set to +inf
    """
    B, Q, E = query_emb.shape
    _, L, D, _ = doc_emb.shape

    doc_emb_flat = doc_emb.reshape(B * L, D, E)

    query_exp = query_emb.unsqueeze(1).expand(B, B * L, Q, E)
    doc_exp = doc_emb_flat.unsqueeze(0).expand(B, B * L, D, E)

    query_exp = query_exp.unsqueeze(3)  # (B, B*L, Q, 1, E)
    doc_exp = doc_exp.unsqueeze(2)      # (B, B*L, 1, D, E)

    dist = torch.norm(query_exp - doc_exp, dim=-1)  # (B, B*L, Q, D)

    query_mask_exp = query_mask.unsqueeze(1).unsqueeze(-1)  # (B, 1, Q, 1)
    dist = dist.masked_fill(query_mask_exp == 0, float('inf'))

    return dist


def compute_max_match_score(query_emb, doc_emb, query_mask):
    """
    Args:
        query_emb:  (B, Q, E)
        doc_emb:    (B, L, D, E)
        query_mask: (B, Q) — 1 for valid tokens, 0 for padding

    Returns:
        scores: (B, L) — higher means more relevant
    """
    B, Q, E = query_emb.shape
    _, L, D, _ = doc_emb.shape

    query_exp = query_emb.unsqueeze(1).unsqueeze(3)  # (B, 1, Q, 1, E)
    doc_exp = doc_emb.unsqueeze(2)                   # (B, L, 1, D, E)

    dist = torch.norm(query_exp - doc_exp, dim=-1)   # (B, L, Q, D)
    neg_dist = -(dist + 1e-6)

    max_over_doc = neg_dist.max(dim=-1).values       # (B, L, Q)

    query_mask_exp = query_mask.unsqueeze(1).to(torch.bool)  # (B, 1, Q)
    max_over_doc = max_over_doc.masked_fill(~query_mask_exp, float('-inf'))

    return max_over_doc.max(dim=-1).values           # (B, L)


def l_reg(binary_codes):
    """
    Args:
        binary_codes: (..., D) float tensor in [0, 1]

    Returns:
        loss: scalar
    """
    codes = binary_codes.reshape(-1, binary_codes.size(-1))
    return (((codes - 0.5).abs() - 0.5) ** 2).mean()


def bit_balance_loss(binary_codes):
    """
    Args:
        binary_codes: (..., D) float tensor in [0, 1]

    Returns:
        loss: scalar
    """
    codes = binary_codes.reshape(-1, binary_codes.size(-1))
    p = codes.mean(dim=0)
    return ((p - 0.5) ** 2).mean()


def cluster_uniformity_loss(binary_codes, doc_mask):
    """
    Args:
        binary_codes: (B, L, N, D) float tensor in {0, 1}
        doc_mask:     (B, L) — 1 for valid docs, 0 for padding

    Returns:
        loss: scalar in [0, 1]
    """
    B, L, N, D = binary_codes.shape
    max_clusters = 2 ** D

    codes_flat = binary_codes.reshape(B, L * N, D)
    mask_flat = doc_mask.unsqueeze(-1).expand(-1, -1, N).reshape(B, L * N).bool()

    powers = (2 ** torch.arange(D, device=binary_codes.device)).float()
    cluster_ids = torch.matmul(codes_flat.float(), powers).long()  # (B, L*N)

    offsets = torch.arange(B, device=binary_codes.device).unsqueeze(1) * max_clusters
    cluster_ids_offset = cluster_ids + offsets

    valid_ids = cluster_ids_offset[mask_flat]
    unique_ids = torch.unique(valid_ids) % max_clusters
    freqs = torch.bincount(unique_ids, minlength=max_clusters).float()
    freqs = freqs[freqs > 0]

    probs = freqs / freqs.sum()
    entropy = -(probs * probs.log()).sum()

    max_entropy = torch.log(torch.tensor(freqs.sum(), device=binary_codes.device, dtype=torch.float))
    return 1.0 - entropy / (max_entropy + 1e-8)

class UniDexLossBase(nn.Module):
    """
    Shared forward logic for UniDex loss variants.
    Subclasses override `_combine_losses` to define the final weighted sum.
    """

    def __init__(self):
        super().__init__()
        self.tau = torch.nn.Parameter(torch.tensor([0.02]), requires_grad=False)
        self.sigmoid = nn.Sigmoid()

    def _compute_l_infonce(self, query_emb, doc_emb, query_mask, doc_level, doc_mask):
        """
        Args:
            query_emb:  (B, Q, E)
            doc_emb:    (B, L, D, E)
            query_mask: (B, Q)
            doc_level:  (B, L)
            doc_mask:   (B, L)

        Returns:
            loss: scalar
        """
        B, L = doc_level.shape

        label_matrix = F.one_hot(
            torch.arange(B * L, device=doc_emb.device), num_classes=B * L
        ).reshape(B, L, -1).float()

        level_pos_mask = (doc_level > 0).int().unsqueeze(-1)  # (B, L, 1)
        label_matrix = label_matrix * level_pos_mask

        level_diff = (doc_level[:, :, None] - doc_level[:, None, :] > 0).int()  # (B, L, L)
        softmax_mask = torch.cat(
            [
                level_diff.permute(1, 0, 2),
                torch.ones(L, B, B * L, device=doc_emb.device),
            ],
            dim=-1,
        )  # (L, B, B*L + L)
        softmax_mask = (
            softmax_mask.reshape(L, -1)[:, : B * B * L]
            .reshape(L, B, B * L)
            .permute(1, 0, 2)
        )  # (B, L, B*L)

        dist = listwise_l2_dist_with_mask(query_emb, doc_emb, query_mask)
        neg_dist = -(dist + 1e-6)
        scores = neg_dist.max(dim=2).values.max(dim=-1).values  # (B, B*L)
        scores = self.sigmoid(scores)
        scores = scores[:, None, :] / self.tau  # (B, 1, B*L)

        combined_mask = (softmax_mask + label_matrix) * doc_mask[:, :, None] * doc_mask.reshape(-1)[None, None, :]
        log_probs = F.log_softmax(scores * combined_mask + (combined_mask - 1) * 1e8, dim=-1)
        label_matrix = label_matrix * doc_mask[:, :, None]
        return -torch.sum(log_probs * label_matrix) / (torch.sum(label_matrix) + 1e-10)

    def _compute_l_match(self, query_emb, doc_emb, query_mask, doc_level, relevance_label, doc_mask):
        """
        Args:
            query_emb:       (B, Q, E)
            doc_emb:         (B, L, D, E)
            query_mask:      (B, Q)
            doc_level:       (B, L)
            relevance_label: (B, L) — float in [0, 1]; −1 means unknown
            doc_mask:        (B, L)

        Returns:
            scores:   (B, L)
            l_match:  scalar
            neg_push: scalar
        """
        scores = compute_max_match_score(query_emb, doc_emb, query_mask)  # (B, L)

        relevance_known = (relevance_label != -1.0)

        pos_mask = (doc_level >= 5) & (relevance_label > 0.8)
        neg_mask = (doc_level <= 2) & (relevance_label <= 0.1) & relevance_known

        l_match = (
            torch.sum(torch.square(0.0 - scores) * pos_mask * doc_mask)
            / (torch.sum(pos_mask * doc_mask) + 1e-6)
        )
        neg_push = None
        return scores, l_match, neg_push

    def _combine_losses(self, l_infonce, l_match, neg_push, loss_reg, **kwargs):
        raise NotImplementedError

    def forward(
        self,
        doc_level,
        relevance_label,
        doc_mask,
        query_block_embedding,
        doc_block_embedding,
        query_block_embedding_int,
        doc_block_embedding_int,
        query_block_embedding_mask,
        doc_block_embedding_mask,
        all_ctr=None,
        ngram_label=None,
    ):
        """
        Args:
            doc_level:                 (B, L)
            relevance_label:           (B, L) — float in [0, 1]; −1 means unknown
            doc_mask:                  (B, L)
            query_block_embedding:     (B, Q, E)
            doc_block_embedding:       (B, L, D, E)
            query_block_embedding_int: (B, Q, E) — quantized
            doc_block_embedding_int:   (B, L, D, E) — quantized
            query_block_embedding_mask:(B, Q)
            doc_block_embedding_mask:  kept for interface compatibility
            all_ctr:                   optional, unused
            ngram_label:               (B, L)

        Returns:
            total_loss:  scalar
            aux_loss:    scalar
            l_infonce:   scalar
            l_match:     scalar
            neg_push:    scalar
            placeholder: (3, 8)
            count:       scalar 1.0
        """
        B, L, D, E = doc_block_embedding.shape
        device = doc_block_embedding.device

        doc_level = doc_level.to(device)
        relevance_label = relevance_label.to(device)
        doc_mask = doc_mask.to(device)
        ngram_label = ngram_label.to(device)

        # cross_query_loss_fn = CrossQueryContrastiveLoss()
        # aux_loss = cross_query_loss_fn(query_block_embedding)
        aux_loss = None

        loss_reg = l_reg(query_block_embedding_int) + l_reg(doc_block_embedding_int)

        scores, l_match, neg_push = self._compute_l_match(
            query_block_embedding, doc_block_embedding,
            query_block_embedding_mask, doc_level, relevance_label, doc_mask,
        )

        l_infonce = self._compute_l_infonce(
            query_block_embedding, doc_block_embedding,
            query_block_embedding_mask, doc_level, doc_mask,
        )

        total_loss = self._combine_losses(
            l_infonce=l_infonce,
            l_match=l_match,
            neg_push=neg_push,
            loss_reg=loss_reg,
        )

        placeholder = torch.rand((3, 8))
        count = torch.tensor(1.0)

        return total_loss, aux_loss, l_infonce, l_match, neg_push, placeholder, count


class UniDexLoss(UniDexLossBase):
    """Total loss = l_infonce + alpha * l_match + beta * loss_reg"""

    def _combine_losses(self, l_infonce, l_match, neg_push, loss_reg, **kwargs):
        return l_infonce + alpha * l_match + beta * loss_reg


class UniDexLossWithNegPush(UniDexLossBase):
    """Total loss = l_infonce + alpha * l_match + beta * loss_reg + gemma * neg_push"""

    def _combine_losses(self, l_infonce, l_match, neg_push, loss_reg, **kwargs):
        return l_infonce + alpha * l_match + beta * loss_reg + gemma * neg_push

