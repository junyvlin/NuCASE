"""
Incremental-session operations for NuCASE.

Training-free inference flow:
  1. Expand orthogonal subspace S via SVD of new-class residuals
     (Orthogonal Complement Concatenation: S_new ⊥ S_old)
  2. Register novel-class prototypes from h_final features
"""

import torch
import torch.nn.functional as F
from tqdm import tqdm


def update_inc_proto(train_loader, model, query_info, vocabulary_info, args, session,
                     image_output=None, label=None, save_proto=False):
    """
    Incremental session: expand S, then add S_new residuals to prototypes.

    Key insight: h_final_new = h_final_old + h_cls @ S_new @ S_newᵀ.
    Since ViT is frozen and S_new ⟂ S_old, we only need to compute the
    incremental residual from the new orthogonal dimensions:
      1. Pass: collect h_cls + h_final (OLD S) + labels
      2. Expand S via SVD → pre-compute P_new = S_new @ S_newᵀ
      3. proto += centroid @ P_new    (base classes)
      4. proto = mean(h_final_old + h_cls @ P_new)  (new classes)

    Args:
        train_loader:  data loader for current session's support set
        model:         Main ViT model (frozen in eval mode)
        query_info:    dict storing prototypes, cls_centroids
        vocabulary_info: (unused)
        args:          config
        session:       current session index (>0)
    """
    if session == 0:
        return

    model.eval()
    start_class = args.base_class + (session - 1) * args.way
    do_expand = not getattr(args, 'no_expand', False)  # -no_expand flag disables S expansion
    update_proto = getattr(args, 'update_proto', False)

    # ── Pass: collect h_cls (for SVD) + v_attr (for prototypes) + labels ─
    cls_list = []
    attr_list = []
    label_list = []

    with torch.no_grad():
        if image_output is None:
            pbar = tqdm(train_loader, desc=f"Pass S{session}")
            for data, labels in pbar:
                data, labels = data.cuda(), labels.cuda()
                h_cls, v_attr, _ = model(data, return_patch_features=False)
                cls_list.append(h_cls.cpu())
                attr_list.append(v_attr.cpu())
                label_list.append(labels.cpu())
        else:
            do_expand = False

    if not cls_list:
        return

    cls_all = torch.cat(cls_list, dim=0)           # [N, D]
    attr_all = torch.cat(attr_list, dim=0)         # [N, k_old]
    label_all = torch.cat(label_list, dim=0)
    new_mask = label_all >= args.base_class
    dst_device = query_info["proto_embed"].device

    # ── Step 1: Expand S via nuis-filtered SVD ───────────────────────
    if do_expand and new_mask.any():
        cls_new = cls_all[new_mask]
        k_old = query_info["proto_embed"].shape[-1]

        S_nuis = query_info.get("S_nuis", None)
        print(f"[*] Expanding S with {cls_new.shape[0]} new-class CLS features...")
        new_labels = label_all[new_mask]
        mmc_gamma = getattr(args, 'mmc_gamma', 1.0)
        do_expand_nuis = not getattr(args, 'no_expand_nuis', False)
        tau_nuis = getattr(args, 'tau_nuis', 0.1)
        k2, S_nuis_task = model.module.expand_S(cls_new, new_labels, S_nuis=S_nuis,
                                                   gamma=mmc_gamma,
                                                   expand_nuis=do_expand_nuis,
                                                   tau_nuis=tau_nuis)

        # Accumulate per-session nuis subspace
        if do_expand_nuis and S_nuis_task.shape[1] > 0:
            if S_nuis is not None and S_nuis.shape[1] > 0:
                query_info["S_nuis"] = torch.cat([S_nuis.cpu(), S_nuis_task.cpu()], dim=1)
            else:
                query_info["S_nuis"] = S_nuis_task.cpu()
            # Also persist to model buffer for checkpointing
            model.module.S_nuis_buffer = query_info["S_nuis"].to(model.module.S_nuis_buffer.device)
            print(f"[*] S_nuis updated: {query_info['S_nuis'].shape[1]} total dims "
                  f"(+{S_nuis_task.shape[1]} this session)")
        elif do_expand_nuis:
            print(f"[*] S_nuis unchanged (k_nuis_task=0 this session)")

        # ── Step 2: (Re)compute new-class prototypes from scratch on S_global ──
        k_new_total = k_old + k2
        dev = model.module.S.device

        if k2 > 0:
            # Old class prototypes: zero-pad new dims
            old_protos = query_info["proto_embed"][:start_class]    # [start_class, 1, k_old]
            old_pad = torch.zeros(start_class, 1, k2, device=dst_device)
            old_expanded = torch.cat([old_protos, old_pad], dim=2)  # [start_class, 1, k_new_total]

            if update_proto:
                centroids = query_info["cls_centroids"][:start_class].to(dev)
                old_residual = centroids @ model.module.S[:, -k2:]
                old_expanded[:, 0, -k2:] = old_residual.to(dst_device)
                print(f"[*] Old class prototypes updated via residual (update_proto=True).")
        else:
            old_expanded = query_info["proto_embed"][:start_class]

        # New classes: h_cls @ S_global → mean → L2 normalize (from scratch)
        S_global = model.module.S.data                                    # [D, k_new_total]
        new_protos_list = []
        new_centroids_list = []
        for class_idx in range(start_class, start_class + args.way):
            class_mask = (label_all == class_idx)
            if class_mask.any():
                h_cls_class = cls_all[class_mask]                         # [n_c, D]
                v_attr_full = h_cls_class.to(dev) @ S_global              # [n_c, k_new_total]
                proto = v_attr_full.mean(0)                                # [k_new_total]
                proto = F.normalize(proto, p=2, dim=-1)
                centroid = h_cls_class.mean(0)                             # [D]
            else:
                proto = torch.zeros(k_new_total)
                centroid = torch.zeros(cls_all.shape[1])
            new_protos_list.append(proto)
            new_centroids_list.append(centroid)

        new_protos = torch.stack(new_protos_list, dim=0).unsqueeze(1)    # [way, 1, k_new_total]
        new_centroids = torch.stack(new_centroids_list, dim=0)           # [way, D]

        # Assemble prototypes: old + new
        query_info["proto_embed"] = torch.cat(
            [old_expanded.to(dst_device), new_protos.to(dst_device)], dim=0
        )
        # Update centroids for potential future use
        if "cls_centroids" in query_info:
            query_info["cls_centroids"] = torch.cat(
                [query_info["cls_centroids"][:start_class].to(dst_device),
                 new_centroids.to(dst_device)], dim=0
            )

        model.module.embed_proto = query_info["proto_embed"].cuda()
        print(f"[*] S: [{k_old}] → [{k_new_total}] (k₂={k2}), "
              f"new class prototypes recomputed from scratch on S_global.")
    else:
        # k₂=0 or no expansion — register new protos on existing S
        new_protos = []
        for class_idx in range(start_class, start_class + args.way):
            class_mask = (label_all == class_idx)
            proto = attr_all[class_mask].mean(0) if class_mask.any() else torch.zeros(attr_all.shape[1])
            new_protos.append(F.normalize(proto, p=2, dim=-1))
        new_protos = torch.stack(new_protos, dim=0).unsqueeze(1)

        old_protos = query_info["proto_embed"][:start_class]
        query_info["proto_embed"] = torch.cat([old_protos, new_protos.to(dst_device)], dim=0)
        model.module.embed_proto = query_info["proto_embed"].cuda()
        print(f"[*] k₂ = 0, new class prototypes registered on existing S.")
