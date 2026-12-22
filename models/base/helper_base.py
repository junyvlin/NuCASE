"""
Base-session training and evaluation functions for NuCASE.

Training flow:
  1. Main ViT forward -> v_attr = h_cls @ S  [B, k]
  2. Attribute alignment loss (per-sample v_attr → DINO class anchor)
  3. Classification loss on v_attr (Margin Cosine against EMA prototypes)
  4. Total: L_cls + lambda_attr * L_attr + lambda_recon * L_recon
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import orthogonal
from tqdm import tqdm

from .loss import (loss_relational_pairwise, loss_recon, loss_margin_cosine,
                   classify_cosine, classify)
from utils import Averager_Loss, Averager, count_acc


# ---------------------------------------------------------------------------
# Base training
# ---------------------------------------------------------------------------

def base_train(session, model, dino_model, trainloader, optimizer, scheduler, epoch,
               query_info, args):
    """Base-session training: EMA prototypes + margin cosine + attribute alignment."""

    print(f"[Base Train] Session {session}, Epoch {epoch}")

    tl = Averager_Loss()
    ta = Averager()
    model.train()
    tqdm_gen = tqdm(trainloader, mininterval=1.0)

    lam_attr_now = getattr(args, 'lambda_attr', 1.0)
    lam_recon_now = args.lambda_recon
    class_attr_tensor = dino_model.class_attr_tensor
    # ── Diagnose attribute distribution sharpness & inter-class distinction ──
    if epoch == 0:
        attr_var_per_class = class_attr_tensor.var(dim=1)
        attr_max_per_class = class_attr_tensor.max(dim=1).values
        attr_nz_frac = (class_attr_tensor > 1e-6).float().mean(dim=1)
        print(f"[DINO attr dict] shape={class_attr_tensor.shape}  (raw sparse)")
        print(f"  var: mean={attr_var_per_class.mean():.6f}  std={attr_var_per_class.std():.6f}  "
              f"range=[{attr_var_per_class.min():.6f}, {attr_var_per_class.max():.6f}]")
        print(f"  max: mean={attr_max_per_class.mean():.6f}  std={attr_max_per_class.std():.6f}")
        print(f"  sparsity: {(1.0 - attr_nz_frac.mean()).item():.2%} zeros  |  "
              f"sum per class = {class_attr_tensor[0].sum():.4f}")
        # Inter-class cosine similarity matrix
        c_norm = F.normalize(class_attr_tensor.float(), p=2, dim=1)
        cos_mat = c_norm @ c_norm.T                        # [C, C]
        diag_mask = ~torch.eye(cos_mat.shape[0], dtype=torch.bool)
        inter_cos = cos_mat[diag_mask]                     # off-diagonal only
        print(f"  inter-class cos: mean={inter_cos.mean():.4f}  std={inter_cos.std():.4f}  "
              f"min={inter_cos.min():.4f}  max={inter_cos.max():.4f}")
        # Nearest-neighbor (most confusable class pair)
        cos_nn = (cos_mat * diag_mask.float()).max(dim=1).values  # per-class NN cos
        print(f"  NN cos: mean={cos_nn.mean():.4f}  std={cos_nn.std():.4f}  "
              f"min={cos_nn.min():.4f}  max={cos_nn.max():.4f}")
    # ───────────────────────────────────────────────
    margin_value = getattr(args, 'margin', 0.4)
    margin2_value = getattr(args, 'margin2', 0.0)
    scale_value = args.scale_value
    use_amp = getattr(args, 'use_amp', True)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    for i, batch in enumerate(tqdm_gen, 1):
        data, train_label = [_.cuda() for _ in batch]

        # ==================== 1. Main ViT forward (AMP autocast) ====================
        with torch.amp.autocast('cuda', enabled=use_amp):
            h_cls, v_attr, F_patch, A_main = model(data, return_patch_features=True)

            # ==================== 2. EMA prototype update =============================
            update_ema_protos(query_info, v_attr.detach(), train_label, args, momentum=0.9)
            ema_prototypes = query_info['proto_ema'].squeeze(1).float().cuda()

            # ==================== 3. Loss computation ================================

            # L_attr: pairwise class-attribute relational matching (ratio only)
            loss_attr = loss_relational_pairwise(v_attr, train_label, class_attr_tensor)

            # L_recon: MSE between CLS token and its projection through S @ S^T
            h_cls_recon = h_cls @ model.module.S @ model.module.S.T
            loss_rec = loss_recon(h_cls.float(), h_cls_recon.float())

            # L_cls: margin cosine loss against EMA prototypes
            loss_cls = loss_margin_cosine(v_attr, ema_prototypes, train_label,
                                          scale=scale_value, margin=margin_value,
                                          margin2=margin2_value)

            # Total loss
            total_loss = loss_cls + lam_attr_now * loss_attr + lam_recon_now * loss_rec

        # ==================== 4. Backward pass (AMP scaled) =========================
        optimizer.zero_grad()
        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # ==================== 5. Accuracy tracking ==================================
        with torch.no_grad():
            logits = classify_cosine(v_attr.float(), ema_prototypes, scale=scale_value)
            acc = count_acc(logits, train_label)

        lrc = optimizer.param_groups[0]['lr']
        tl.add(total_loss.item(), len(train_label))
        ta.add(acc, len(train_label))

        tqdm_gen.set_description(
            'Ses 0, Epo {}, lr={:.6f}, L={:.3f} Cls={:.3f} Attr={:.3f} Recon={:.3f} '
            'acc={:.4f}'.format(
                epoch, lrc, tl.item(), loss_cls.item(), loss_attr.item(), loss_rec.item(),
                 ta.item()))

    # Sync: EMA prototypes become the official prototypes for evaluation
    query_info['proto_embed'] = query_info['proto_ema'].clone().detach()

    tl = tl.item()
    ta = ta.item()
    return tl, ta


# ---------------------------------------------------------------------------
# Testing
# ---------------------------------------------------------------------------

def test(model, test_set, testloader, epoch, args, session, query_info):
    """
    Test/evaluation for base session.

    Uses cosine classification with stored class prototypes.
    """
    test_class = args.base_class + session * args.way
    model.eval()
    vl = Averager_Loss()
    va = Averager()
    va_base = Averager()
    va_new = Averager()
    va_base_given_new = Averager()
    va_new_given_base = Averager()
    print("[Test Phase] Session: {}".format(session))

    with torch.no_grad():
        tqdm_gen = tqdm(testloader)
        for i, batch in enumerate(tqdm_gen, 1):
            data, test_label = [_.cuda() for _ in batch]

            # Forward: v_attr = h_cls @ S is the main classification feature
            _, v_attr, _ = model(data, return_patch_features=False)

            embed_proto = query_info['proto_embed'].float().cuda()

            logits = classify(v_attr, embed_proto,
                              temperature=args.temperature, cls_strategy='cosine')
            loss = F.cross_entropy(logits, test_label)

            acc = count_acc(logits, test_label)

            base_idxs = test_label < args.base_class
            if torch.any(base_idxs):
                acc_base = count_acc(logits[base_idxs, :args.base_class], test_label[base_idxs])
                acc_base_given_new = count_acc(logits[base_idxs, :], test_label[base_idxs])
                va_base.add(acc_base, len(test_label[base_idxs]))
                va_base_given_new.add(acc_base_given_new, len(test_label[base_idxs]))

            new_idxs = test_label >= args.base_class
            if torch.any(new_idxs):
                acc_new = count_acc(logits[new_idxs, args.base_class:],
                                    test_label[new_idxs] - args.base_class)
                acc_new_given_base = count_acc(logits[new_idxs, :], test_label[new_idxs])
                va_new.add(acc_new, len(test_label[new_idxs]))
                va_new_given_base.add(acc_new_given_base, len(test_label[new_idxs]))

            vl.add(loss.item(), len(test_label))
            va.add(acc, len(test_label))

        vl = vl.item()
        va = va.item()
        va_base = va_base.item()
        va_new = va_new.item()
        va_base_given_new = va_base_given_new.item()
        va_new_given_base = va_new_given_base.item()

    print('epo {}, test, loss={:.4f} acc={:.4f}'.format(epoch, vl, va))
    print('base only accuracy: {:.4f}, new only accuracy: {:.4f}'.format(va_base, va_new))
    print('base acc given new : {:.4f}'.format(va_base_given_new))
    print('new acc given base : {:.4f}'.format(va_new_given_base))

    logs = dict(num_session=session + 1, acc=va, base_acc=va_base, new_acc=va_new,
                base_acc_given_new=va_base_given_new, new_acc_given_base=va_new_given_base)

    return vl, va, logs


# ---------------------------------------------------------------------------
# Build base prototypes from validation set
# ---------------------------------------------------------------------------

def build_base_proto(train_loader, model, query_info, args, load_proto=False, save_proto=False):
    """
    Build base-class prototypes from validation set using h_final features.
    OOD routing disabled — tau_threshold set to inf.
    """
    if load_proto:
        print("[Load Proto] Session: 0")
        query_info["proto_embed"] = model.module.embed_proto.cpu()
        query_info["proto_ema"] = query_info["proto_embed"].cuda()
        query_info["tau_threshold"] = float('inf')
        model.train()
        return
    if save_proto:
        print("Generating original embedding!")

    print("[Build Proto] Session: 0")
    model.eval()

    embed_list = []
    cls_list = []
    label_list = []

    with torch.no_grad():
        tqdm_gen = tqdm(train_loader)
        for i, batch in enumerate(tqdm_gen, 1):
            data, label = [_.cuda() for _ in batch]

            h_cls, v_attr, _ = model(data, return_patch_features=False)
            cls_list.append(h_cls.cpu())
            embed_list.append(v_attr.cpu())
            label_list.append(label.cpu())

    embed_list = torch.cat(embed_list, dim=0)        # [N, k]
    cls_list = torch.cat(cls_list, dim=0)            # [N, D]
    label_list = torch.cat(label_list, dim=0)

    # ── Initialize S via SVD of all CLS features (first build only) ─────
    # if not load_proto and not save_proto and cls_list.shape[0] > 0 \
    #    and not query_info.get("_s_initialized", False):
    #     k = model.module.S.shape[1]
    #     print(f"[*] Initializing S via SVD of {cls_list.shape[0]} CLS features "
    #           f"(D={cls_list.shape[1]}, k={k})...")
    #     _, S_vals, Vt = torch.linalg.svd(cls_list.float(), full_matrices=False)
    #     S_init = Vt.T[:, :k]  # top-k right singular vectors [D, k]
    #     # Replace S (must handle orthogonal parametrization), move to CUDA
    #     torch.nn.utils.parametrize.remove_parametrizations(
    #         model.module, 'S', leave_parametrized=False)
    #     model.module.S = nn.Parameter(S_init.cuda())
    #     orthogonal(model.module, 'S')
    #     print(f"[*] S initialized from data SVD, singular values: "
    #           f"{S_vals[:5].tolist()}...")
    #     query_info["_s_initialized"] = True

    # Compute per-class v_attr prototypes + h_cls centroids
    proto_embed_list = []
    cls_centroids = []
    for class_index in range(args.base_class):
        data_index = (label_list == class_index).nonzero().squeeze(-1)
        proto = embed_list[data_index].mean(0)
        proto = F.normalize(proto, p=2, dim=-1)
        proto_embed_list.append(proto)
        cls_centroids.append(cls_list[data_index].mean(0))

    proto_embed_list = torch.stack(proto_embed_list, dim=0)  # [num_base, k]
    cls_centroids = torch.stack(cls_centroids, dim=0)        # [num_base, D]
    print(f"[*] Data prototypes built: {proto_embed_list.shape}")

    proto_embed_list = proto_embed_list.unsqueeze(1)           # [num_base, 1, k]

    if save_proto:
        query_info["proto_embed_origin"] = proto_embed_list
        return

    query_info["proto_embed"] = proto_embed_list
    query_info["cls_centroids"] = cls_centroids                # [num_base, D] for S expansion
    query_info["proto_ema"] = proto_embed_list.cuda()
    model.module.embed_proto = query_info["proto_embed"].cuda()

    # OOD threshold disabled
    query_info["tau_threshold"] = float('inf')
    print("[*] OOD threshold τ = inf (OOD routing disabled)")

    model.train()


def update_ema_protos(query_info, batch_features, batch_labels, args, momentum=0.9):
    """EMA update for class prototypes (used in base training)."""
    with torch.no_grad():
        unique_classes = torch.unique(batch_labels)
        ema_protos = query_info['proto_ema']

        for cls_idx in unique_classes:
            cls_features = batch_features[batch_labels == cls_idx].mean(dim=0)
            cls_features = F.normalize(cls_features, p=2, dim=-1)
            if ema_protos[cls_idx].sum() == 0:
                ema_protos[cls_idx] = cls_features
            else:
                ema_protos[cls_idx] = momentum * ema_protos[cls_idx] + (1 - momentum) * cls_features

        query_info['proto_ema'] = F.normalize(ema_protos, p=2, dim=-1)


def extract_nuis_subspace(model, dataloader, query_info, args):
    """
    Extract S_nuis from base class CLS residuals using class-aware SVD.

    Class-aware scaling: each class's residuals are divided by their per-class
    mean L2 norm, preventing high-variance classes from dominating the SVD.
    Then adaptive k_nuis via tau_nuis threshold on relative MSE.

    Steps:
      1. Collect base class CLS features F [N, D] + labels
      2. Call model.module.extract_nuis_subspace(F, labels, tau_nuis)
         (class-aware scaling + SVD + adaptive k_nuis)
      3. Store S_nuis in query_info

    S_nuis is scaffolding only — never used in forward pass or classification.
    """
    model.eval()
    cls_list = []
    label_list = []
    with torch.no_grad():
        for data, labels in tqdm(dataloader, desc="Extracting S_nuis"):
            data = data.cuda()
            h_cls, _, _ = model(data, return_patch_features=False)
            cls_list.append(h_cls.cpu())
            label_list.append(labels.cpu())

    F = torch.cat(cls_list, dim=0)               # [N, D]
    labels = torch.cat(label_list, dim=0)          # [N]
    tau_nuis = getattr(args, 'tau_nuis', 0.10)

    # Delegate to VIT_Network method (has class-aware scaling)
    S_nuis = model.module.extract_nuis_subspace(F, labels, tau_nuis=tau_nuis)
    k_nuis = S_nuis.shape[1]

    query_info["S_nuis"] = S_nuis
    query_info["k_nuis"] = k_nuis

    # Persist to model buffer for checkpoint save/load
    model.module.S_nuis_buffer = S_nuis.to(model.module.S_nuis_buffer.device)

    model.train()
    return S_nuis, k_nuis


def print_model_parameters(model, trainable_only=False):
    """Print model parameter information."""
    total_params = 0
    trainable_params = 0

    print("\n" + "=" * 80)
    print(f"{'Parameter Name':<60} {'Shape':<20} {'Trainable':<10} {'Count':<12}")
    print("-" * 80)

    for name, param in model.named_parameters():
        if not trainable_only or (trainable_only and param.requires_grad):
            param_count = param.numel()
            total_params += param_count
            if param.requires_grad:
                trainable_params += param_count
            print(f"{name:<60} {str(list(param.shape)):<20} {str(param.requires_grad):<10} {param_count:<12,}")

    print("=" * 80)
    print(f"Total parameters: {total_params:,}")
    if trainable_only:
        print(f"Trainable parameters (shown): {trainable_params:,}")
    else:
        print(f"Trainable parameters: {trainable_params:,}")
    print("=" * 80 + "\n")
