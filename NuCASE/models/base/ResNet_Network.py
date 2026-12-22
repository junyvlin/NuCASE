import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.nn.utils.parametrizations import orthogonal
import numpy as np
import torchvision.models as models


class RES_MYNET(nn.Module):
    """
    ResNet backbone with orthogonal subspace projection S (parallel to VIT_MYNET).

    Architecture:
      - ImageNet-pretrained ResNet18, full fine-tuning (base session)
      - Feature map before pooling: [B, 512, 7, 7] for 224x224 input
      - h_cls = GAP over spatial dims [B, 512] (analogous to ViT CLS token)
      - F_patch = spatial grid flattened [B, 49, 512] (analogous to ViT patches)
      - Orthogonal subspace S in R^{D x k} (S^T S = I_k) on Stiefel manifold
      - v_attr = h_cls @ S  [B, k] — attribute-space feature for classification
      - EMA prototypes in k-dim space, zero-padded when S expands
    """

    def __init__(self, args):
        super().__init__()

        self.args = args
        self.ft_method = getattr(args, 'ft_method', 'lora')
        self.num_features = 512  # ResNet18 feature dimension
        D, k = self.num_features, args.attr_num

        # ------------------- Load ResNet backbone -------------------
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        # Remove final pooling and FC, keep conv features: [B, 512, H, W]
        self.features = nn.Sequential(*list(resnet.children())[:-2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # kept for potential use
        print('ResNet-18 loaded with ImageNet-1K pretrained weights.')

        self.seen_classes = args.base_class

        # ------------------- Full fine-tuning (base session) -------------------
        # ResNet is fully unfrozen by default; controlled via optimizer params
        self.ft_method = 'full'  # ResNet always full fine-tune

        # ------------------- Residual scale alpha (learnable) -------------------
        self.alpha = nn.Parameter(torch.tensor(0.5))

        # ------------------- Orthogonal subspace matrix S on Stiefel manifold -------------------
        self.S = nn.Parameter(torch.randn(D, k))
        with torch.no_grad():
            Q, _ = torch.linalg.qr(torch.randn(D, k))
            self.S.copy_(Q)
        if not getattr(args, 'no_ortho', False):
            orthogonal(self, "S")
            print(f"[*] Orthogonal subspace S initialized: [{D}, {k}], "
                  f"S^T S = I_k enforced via Stiefel retraction.")
        else:
            print(f"[*] Orthogonal subspace S initialized: [{D}, {k}], "
                  f"NO orthogonal constraint (ablation).")

        # ------------------- Buffer for prototypes (k-dim) -------------------
        self.register_buffer('embed_proto', torch.zeros(args.base_class, 1, k))
        # ------------------- Buffer for accumulated S_nuis -------------------
        self.register_buffer('S_nuis_buffer', torch.empty(D, 0))

    def update_seen_classes(self, new_classes):
        print('new classes for this session:\n', new_classes)
        self.mask = torch.zeros(self.args.num_classes, device='cuda')
        self.mask[:self.seen_classes] = -torch.inf
        self.seen_classes += len(new_classes)

    def forward(self, x, return_patch_features=False):
        """
        Forward pass. Main output is v_attr = h_cls @ S  [B, k].

        Args:
            x: input images [B, C, H, W]
            return_patch_features: also return raw pooled/patch features

        Returns:
            v_attr:     [B, k]   pooled feature projected to attribute space (main feature)
            A_main:     [B, N, k] spatial patch features projected to attribute space
            (plus h_cls, F_patch if return_patch_features=True)
        """
        feat_map = self.features(x)                            # [B, 512, H, W]  e.g. [B, 512, 7, 7]
        B, C, H, W = feat_map.shape
        N = H * W                                              # e.g. 49

        h_cls = feat_map.mean(dim=[2, 3])                       # [B, 512]  GAP
        F_patch = feat_map.reshape(B, C, N).transpose(1, 2)     # [B, 49, 512]

        # Project pooled feature and patches to attribute space via S
        v_attr = h_cls @ self.S                                 # [B, k]
        A_main = F_patch @ self.S                               # [B, 49, k]

        if return_patch_features:
            return h_cls, v_attr, F_patch, A_main
        return h_cls, v_attr, A_main

    def expand_S(self, new_features, labels, S_nuis=None, gamma=1.0,
                 expand_nuis=True, tau_nuis=0.1):
        """
        Expand orthogonal subspace S via MMC-LDA on cleaned features.
        (Identical logic to VIT_MYNET.expand_S)
        """
        D = self.num_features
        device = self.S.device

        with torch.no_grad():
            S_old = self.S.data                                      # [D, k1]
            F_novel = new_features.to(device).float()                 # [N, D]
            labels = labels.to(device)
            unique_classes = torch.unique(labels)
            W = len(unique_classes)

            # Step 1: Double filter
            F_clean = F_novel - F_novel @ S_old @ S_old.T             # [N, D]
            if S_nuis is not None and S_nuis.shape[1] > 0:
                S_n = S_nuis.to(device)
                F_clean = F_clean - F_novel @ S_n @ S_n.T
                print(f"[expand_S] Double filter: S_nuis [{D}, {S_nuis.shape[1]}] removed")

            print(f"[expand_S] W = {W} classes, gamma = {gamma}, N = {F_novel.shape[0]} samples")

            # Step 2: Compute Between-class (Sb) and Within-class (Sw) scatter
            global_mean = F_clean.mean(dim=0, keepdim=True)           # [1, D]
            Sb = torch.zeros((D, D), device=device, dtype=torch.float32)
            Sw = torch.zeros((D, D), device=device, dtype=torch.float32)

            for c in unique_classes:
                X_c = F_clean[labels == c]                            # [K_c, D]
                K_c = X_c.shape[0]
                mean_c = X_c.mean(dim=0, keepdim=True)                # [1, D]

                diff_b = mean_c - global_mean
                Sb += K_c * (diff_b.T @ diff_b)

                X_centered = X_c - mean_c
                Sw += X_centered.T @ X_centered

            # Step 3: M_mmc = Sb - gamma * Sw -> eigen-decomposition
            M_mmc = Sb - gamma * Sw
            eigenvalues, eigenvectors = torch.linalg.eigh(M_mmc)
            eigenvalues = eigenvalues.flip(0)
            eigenvectors = eigenvectors.flip(1)

            k2_max = W - 1
            threshold = max(1e-6, eigenvalues[0].item() * 1e-4)
            n_pos = (eigenvalues > threshold).sum().item()
            k2 = min(n_pos, k2_max)
            retained_energy = (eigenvalues[:k2].sum().item() /
                               max(eigenvalues[:n_pos].sum().item(), 1e-12) * 100
                               if k2 > 0 else 0)

            top_n = min(10, len(eigenvalues))
            print(f"[expand_S] MMC eigenvalues (top {top_n}):")
            evals_np = eigenvalues[:top_n].cpu().numpy()
            for i in range(0, top_n, 5):
                chunk = '  '.join(f'lambda[{i+j}]={evals_np[i+j]:+.3e}'
                                  for j in range(5) if i+j < top_n)
                print(f"  {chunk}")
            print(f"  pos={n_pos}  k2={k2}/{k2_max}  energy={retained_energy:.1f}%")

            if k2 == 0:
                print("[expand_S] No positive eigenvalues -> skip expansion.")
                return 0, torch.empty(D, 0, device=device)

            S_task = eigenvectors[:, :k2]                              # [D, k2]

            cross_old = (S_old.T @ S_task).abs().max().item()
            print(f"[expand_S] max |S_old^T S_task| = {cross_old:.2e} (approx 0)")
            if S_nuis is not None and S_nuis.shape[1] > 0:
                cross_nuis = (S_nuis.to(device).T @ S_task).abs().max().item()
                print(f"[expand_S] max |S_nuis^T S_task| = {cross_nuis:.2e} (approx 0)")

            # Step 4: Concatenate
            k1 = S_old.shape[1]
            S_expanded = torch.cat([S_old, S_task], dim=1)             # [D, k1 + k2]

            import torch.nn.utils.parametrize as P
            if P.is_parametrized(self, 'S'):
                P.remove_parametrizations(self, 'S', leave_parametrized=False)
            self.S = nn.Parameter(S_expanded)
            if not getattr(self.args, 'no_ortho', False):
                orthogonal(self, 'S')
            print(f"[expand_S] S expanded: [{D}, {k1}] -> [{D}, {k1 + k2}], "
                  f"k2 = {k2} (<= W-1 = {k2_max}), MMC-LDA, "
                  f"{'S^T S approx I via Stiefel retraction.' if not getattr(self.args, 'no_ortho', False) else 'no orthogonal constraint (ablation).'}")

            # Step 5 (optional): extract per-session nuis subspace
            S_nuis_task = torch.empty(D, 0, device=device)
            if expand_nuis:
                F_residual = F_clean - F_clean @ S_task @ S_task.T
                # Inline class-aware SVD (same logic as VIT_MYNET._adaptive_svd)
                F_scaled = F_residual.clone()
                for c in unique_classes:
                    mask = (labels == c)
                    if mask.sum() > 0:
                        mu_c = F_residual[mask].norm(dim=1).mean()
                        if mu_c > 1e-8:
                            F_scaled[mask] = F_residual[mask] / mu_c
                _, sigma, Vt = torch.linalg.svd(F_scaled.float(), full_matrices=False)
                sigma_sq = sigma ** 2
                M = len(sigma); total_energy = sigma_sq.sum().item()
                cumsum_rev = torch.flip(torch.cumsum(torch.flip(sigma_sq, [0]), dim=0), [0])
                rel_mse = torch.zeros(M + 1, device=cumsum_rev.device)
                rel_mse[:M] = cumsum_rev / max(total_energy, 1e-12); rel_mse[0] = 1.0
                k_nuis = int(torch.argmax((rel_mse <= tau_nuis).float()).item())
                retained = (1.0 - rel_mse[k_nuis].item()) * 100
                print(f"[S_nuis_s{k1//10}] Class-aware SVD: {W} classes, "
                      f"τ={tau_nuis}, k_nuis={k_nuis}, "
                      f"retained {retained:.1f}% energy, total={total_energy:.2f}")
                if k_nuis > 0:
                    S_nuis_task = Vt.T[:, :k_nuis]
                    if S_nuis_task.shape[1] > k2:
                        S_nuis_task = S_nuis_task[:, :k2]
                        print(f"  S_nuis_task capped to k2={k2}")
                    print(f"[expand_S] S_nuis_task extracted: +{S_nuis_task.shape[1]} dims")

            return k2, S_nuis_task

    def extract_nuis_subspace(self, base_features, base_labels, tau_nuis=0.1):
        """
        Extract S_nuis from base-class residual features using class-aware SVD.
        (Identical logic to VIT_MYNET.extract_nuis_subspace)
        """
        D = self.num_features
        device = self.S.device
        with torch.no_grad():
            F = base_features.to(device).float()
            S_old = self.S.data

            F_res = F - F @ S_old @ S_old.T                              # [N, D]

            F_res_scaled = F_res.clone()
            unique_labels = torch.unique(base_labels.to(device))
            for c in unique_labels:
                mask = (base_labels.to(device) == c)
                if mask.sum() > 0:
                    mu_c = F_res[mask].norm(dim=1).mean()
                    if mu_c > 1e-8:
                        F_res_scaled[mask] = F_res[mask] / mu_c

            U, sigma, Vt = torch.linalg.svd(F_res_scaled.float(), full_matrices=False)
            sigma_sq = sigma ** 2
            M = len(sigma)
            total_energy = sigma_sq.sum().item()

            cumsum_rev = torch.flip(torch.cumsum(torch.flip(sigma_sq, [0]), dim=0), [0])
            rel_mse = torch.zeros(M + 1, device=cumsum_rev.device)
            rel_mse[:M] = cumsum_rev / max(total_energy, 1e-12)
            rel_mse[0] = 1.0

            k_nuis = int(torch.argmax((rel_mse <= tau_nuis).float()).item())
            retained = (1.0 - rel_mse[k_nuis].item()) * 100

            print(f"[S_nuis] Class-aware SVD: {len(unique_labels)} base classes, "
                  f"tau={tau_nuis}, k_nuis={k_nuis}, "
                  f"retained {retained:.1f}% energy, total={total_energy:.2f}")

            if k_nuis == 0:
                return torch.empty(D, 0, device=device)

            S_nuis = Vt.T[:, :k_nuis]                                    # [D, k_nuis]
            return S_nuis

    def compute_residual(self, h_cls):
        """
        Compute orthogonal residual: h_res = (I - S @ S^T) @ h_cls.
        Used for OOD detection.
        """
        proj = h_cls @ self.S @ self.S.T
        h_res = h_cls - proj
        return h_res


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


if __name__ == '__main__':
    # Quick test
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('-attr_num', type=int, default=384)
    parser.add_argument('-base_class', type=int, default=100)
    parser.add_argument('-num_classes', type=int, default=200)
    parser.add_argument('-image_encoder', type=str, default='resnet')
    args = parser.parse_args([])

    model = RES_MYNET(args)
    print(f"\nnum_features = {model.num_features}")
    print(f"S shape = {model.S.shape}")

    # Dummy forward
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        h_cls, v_attr, A_main = model(x)
        print(f"Input:  {x.shape}")
        print(f"h_cls:  {h_cls.shape}")
        print(f"v_attr: {v_attr.shape}")
        print(f"A_main: {A_main.shape}")

        h_cls2, v_attr2, F_patch, A_main2 = model(x, return_patch_features=True)
        print(f"F_patch: {F_patch.shape}")
        print(f"\nS^T S approx I: {(model.S.T @ model.S).abs().max().item():.6f}")

    print_model_parameters(model, trainable_only=True)
