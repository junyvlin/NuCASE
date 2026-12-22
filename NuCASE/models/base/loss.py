import torch
import torch.nn.functional as F


def loss_recon(F_patch, F_recon):
    return F.mse_loss(F_recon, F_patch)


def classify_cosine(h_final, prototypes, scale=30.0):
    h_norm = F.normalize(h_final.float(), p=2, dim=-1)
    if prototypes.dim() == 3:
        prototypes = prototypes.squeeze(1)
    p_norm = F.normalize(prototypes.float(), p=2, dim=-1)
    return scale * (h_norm @ p_norm.T)


def loss_margin_cosine(h_final, classifier_weight, labels, scale=30.0, margin=0.4, margin2=0.0):
    h_norm = F.normalize(h_final.float(), p=2, dim=1)
    w_norm = F.normalize(classifier_weight.float(), p=2, dim=1)
    cos_theta = h_norm @ w_norm.T

    batch_idx = torch.arange(len(labels), device=labels.device)
    cos_theta[batch_idx, labels] -= margin
    if margin2 > 0:
        mask = torch.ones_like(cos_theta, dtype=torch.bool)
        mask[batch_idx, labels] = False
        cos_theta[mask] += margin2

    return F.cross_entropy(scale * cos_theta, labels)


def loss_relational_pairwise(v_attr, labels, class_attr_tensor):
    unique_labels = torch.unique(labels)
    m = len(unique_labels)
    if m < 2:
        return torch.tensor(0.0, device=v_attr.device)

    v_class = torch.stack([v_attr[labels == l].mean(0) for l in unique_labels])
    d_class = class_attr_tensor[unique_labels.cpu()].to(v_attr.device)

    v_norm = F.normalize(v_class, p=2, dim=-1)
    d_norm = F.normalize(d_class, p=2, dim=-1)

    S_v = v_norm @ v_norm.T
    S_d = d_norm @ d_norm.T

    off_mask = ~torch.eye(m, dtype=torch.bool, device=v_attr.device)
    S_v_off = S_v[off_mask]
    S_d_off = S_d[off_mask]

    S_v_norm = F.normalize(S_v_off, p=2, dim=0)
    S_d_norm = F.normalize(S_d_off, p=2, dim=0)

    return 1.0 - (S_v_norm * S_d_norm).sum()


def classify(g_v, g_l_all, temperature=0.07, cls_strategy="cosine"):
    g_v = g_v.squeeze(1) if g_v.dim() > 2 else g_v
    g_l_all = g_l_all.squeeze(1) if g_l_all.dim() > 2 else g_l_all

    g_v_norm = F.normalize(g_v.float(), p=2, dim=1)
    g_l_norm = F.normalize(g_l_all.float(), p=2, dim=1)
    return torch.mm(g_v_norm, g_l_norm.t()) / temperature
