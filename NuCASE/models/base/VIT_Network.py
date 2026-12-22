import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.nn.utils.parametrizations import orthogonal
import numpy as np

from transformers import ViTModel
from transformers import CLIPVisionModel

from peft import LoraConfig, get_peft_model

from .prompt_utils import create_prompts, forward_vit_with_prompts


class VIT_MYNET(nn.Module):
    """
    Main ViT with configurable fine-tuning + orthogonal subspace projection S.

    Architecture:
      - Frozen ViT backbone, fine-tuned via LoRA or Prompt Tuning

      - Orthogonal subspace S ∈ R^{D×k} (SᵀS = I_k) on Stiefel manifold
      - v_attr = h_cls @ S  [B, k] — attribute-space feature for classification
      - EMA prototypes in k-dim space, zero-padded when S expands
    """

    def __init__(self, args):
        super().__init__()

        self.args = args
        self.ft_method = getattr(args, 'ft_method', 'lora')
        self.num_features = 768  # ViT-B/16 feature dimension
        D, k = self.num_features, args.attr_num

        # ------------------- Load visual backbone -------------------
        if args.image_encoder == 'vit':
            vit_weights = getattr(args, 'vit_weights', 'in21k')
            local_path = f"./local_models/vit_localpath_{vit_weights}"
            hf_path = f"google/vit-base-patch16-224{'-in21k' if vit_weights == 'in21k' else ''}"
            try:
                self.visual_model = ViTModel.from_pretrained(local_path)
                print(f'ViT-B/16 ({vit_weights}) loaded from local path: {local_path}')
            except:
                self.visual_model = ViTModel.from_pretrained(hf_path)
                print(f'ViT-B/16 ({vit_weights}) downloaded from HuggingFace: {hf_path}')
        elif args.image_encoder == 'clip':
            try:
                self.visual_model = CLIPVisionModel.from_pretrained("./local_models/clip_localpath32")
                print('CLIP(Vision) loaded from local path.')
            except:
                self.visual_model = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")
                print('CLIP(Vision) downloaded from HuggingFace.')

        self.seen_classes = args.base_class

        # ------------------- Freeze ViT backbone -------------------
        for name, p in self.visual_model.named_parameters():
            p.requires_grad = False

        # ------------------- Fine-tuning: LoRA or Prompt -------------------
        if self.ft_method == 'lora':
            lora_layers = getattr(args, 'lora_layers', 0)
            if 0 < lora_layers < 12:
                target_modules = []
                for i in range(lora_layers):
                    target_modules.append(f"layers.{i}.attention.q_proj")
                    target_modules.append(f"layers.{i}.attention.v_proj")
                print(f"[*] Injecting LoRA into ViT layers 0-{lora_layers-1}...")
            else:
                target_modules = ["q_proj", "v_proj"]
                print("[*] Injecting LoRA into all 12 ViT layers...")

            lora_config = LoraConfig(
                r=args.r,
                lora_alpha=16,
                target_modules=target_modules,
                lora_dropout=0.1,
                bias="none",
            )
            self.visual_model = get_peft_model(self.visual_model, lora_config)
            self.visual_model.print_trainable_parameters()

        elif self.ft_method == 'prompt':
            self.prompt_layers = getattr(args, 'prompt_layers', 8)
            self.prompt_length = getattr(args, 'prompt_length', 5)
            self.prompts = create_prompts(
                self.prompt_layers, self.prompt_length, D
            )
            print(f"[*] Prompt tuning: layers 1-{self.prompt_layers}, "
                  f"{self.prompt_length} prompts/layer, "
                  f"total params: {self.prompts.numel():,}")

        # ------------------- Orthogonal subspace matrix S on Stiefel manifold -------------------
        # S ∈ R^{D×k}, constraint: S^T S = I_k
        # The orthogonal parametrization auto-retracts S to the Stiefel manifold
        # after every optimizer.step(), guaranteeing strict orthogonality.
        self.S = nn.Parameter(torch.randn(D, k))
        with torch.no_grad():
            Q, _ = torch.linalg.qr(torch.randn(D, k))
            self.S.copy_(Q)
        if not getattr(args, 'no_ortho', False):
            orthogonal(self, "S")
            print(f"[*] Orthogonal subspace S initialized: [{D}, {k}], S^T S = I_k enforced via Stiefel retraction.")
        else:
            print(f"[*] Orthogonal subspace S initialized: [{D}, {k}], NO orthogonal constraint (ablation).")

        # ------------------- Residual scale α (learnable) -------------------
        self.alpha = nn.Parameter(torch.tensor(0.5))

        # ------------------- Buffer for prototypes (D-dim) -------------------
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
            return_patch_features: also return raw patch tokens (for alignment loss)

        Returns:
            v_attr:     [B, k]   CLS token projected to attribute space (main feature)
            A_main:     [B, N, k] patch features projected to attribute space
            (plus h_cls, F_patch if return_patch_features=True)
        """
        if self.ft_method == 'prompt':
            hidden_states = forward_vit_with_prompts(
                self.visual_model, x, self.prompts, self.prompt_layers
            )  # [B, N+1, D]
        else:
            visual_output = self.visual_model(x)
            hidden_states = visual_output.last_hidden_state  # [B, N+1, D]

        hidden_states = hidden_states          # [B, N+1, D]

        h_cls = hidden_states[:, 0, :]                    # [B, D]
        F_patch = hidden_states[:, 1:, :]                  # [B, N, D]

        # Project CLS and patches to attribute space via S
        v_attr = h_cls @ self.S                            # [B, k]
        A_main = F_patch @ self.S                          # [B, N, k]

        if return_patch_features:
            return h_cls, v_attr, F_patch, A_main
        return h_cls, v_attr, A_main

    def expand_S(self, new_features, labels, S_nuis=None, gamma=1.0,
                 expand_nuis=True, tau_nuis=0.1):
        """
        Expand orthogonal subspace S via MMC-LDA on cleaned features.

        Maximum Margin Criterion: maximise tr(V^T (Sb - γ·Sw) V), s.t. V^T V = I.

          1. Double filter: F_clean = F - F @ S @ S^T - F @ S_nuis @ S_nuis^T
          2. Compute Sb, Sw from class labels → M_mmc = Sb - γ·Sw
          3. Eigen-decomposition (eigh) → k₂ = min(positive eigenvalues, W-1)
          4. S_global = [S_old || S_task]
          5. (optional) Extract S_nuis_task from F_clean ⊖ S_task residuals

        Args:
            new_features:  [N, D] CLS features from new class samples
            labels:        [N]    class labels for supervised MMC
            S_nuis:       [D, k_nuis] nuis subspace (or None)
            gamma:         MMC class compactness weight (default 1.0)
            expand_nuis:  if True, also extract per-session nuis subspace
            tau_nuis:     threshold for adaptive k_nuis
        Returns:
            k2:            number of new dimensions added (0 if no expansion)
            S_nuis_task:  [D, k_nuis_t] per-session nuis subspace (or empty)
        """
        D = self.num_features
        k1 = self.S.shape[1]
        device = self.S.device

        with torch.no_grad():
            S_old = self.S.data  # [D, k1]
            F_novel = new_features.to(device).float()  # [N, D]
            labels = labels.to(device)
            unique_classes = torch.unique(labels)
            W = len(unique_classes)

            # Step 1: Double filter
            F_clean = F_novel - F_novel @ S_old @ S_old.T  # [N, D]
            if S_nuis is not None and S_nuis.shape[1] > 0:
                S_n = S_nuis.to(device)
                F_clean = F_clean - F_novel @ S_n @ S_n.T
                print(f"[expand_S] Double filter: S_nuis [{D}, {S_nuis.shape[1]}] removed")

            use_svd = getattr(self.args, 'svd_expand', False)
            if use_svd:
                print(f"[expand_S] W = {W} classes, N = {F_novel.shape[0]} samples, mode=SVD")
                # Pure SVD on cleaned features (no class-label scatter matrices)
                _, sigma, Vt = torch.linalg.svd(F_clean.float(), full_matrices=False)
                eigenvalues = sigma ** 2          # squared singular values = "energy"
                eigenvectors = Vt.T                # right singular vectors [D, M]
            else:
                print(f"[expand_S] W = {W} classes, γ = {gamma}, N = {F_novel.shape[0]} samples")

                # Step 2: Compute Between-class (Sb) and Within-class (Sw) scatter
                global_mean = F_clean.mean(dim=0, keepdim=True)
                Sb = torch.zeros((D, D), device=device, dtype=torch.float32)
                Sw = torch.zeros((D, D), device=device, dtype=torch.float32)

                for c in unique_classes:
                    X_c = F_clean[labels == c]
                    K_c = X_c.shape[0]
                    mean_c = X_c.mean(dim=0, keepdim=True)
                    diff_b = mean_c - global_mean
                    Sb += K_c * (diff_b.T @ diff_b)
                    X_centered = X_c - mean_c
                    Sw += X_centered.T @ X_centered

                # Step 4: M_mmc = Sb - γ·Sw → eigen-decomposition
                M_mmc = Sb - gamma * Sw
                eigenvalues, eigenvectors = torch.linalg.eigh(M_mmc)
                eigenvalues = eigenvalues.flip(0)
                eigenvectors = eigenvectors.flip(1)

            # k₂ = number of positive eigenvalues (> relative threshold), capped at W-1
            k2_max = W - 1
            threshold = max(1e-6, eigenvalues[0].item() * 1e-4)  # adaptive: 0.01% of top eigenvalue
            n_pos = (eigenvalues > threshold).sum().item()
            k2 = min(n_pos, k2_max)
            retained_energy = eigenvalues[:k2].sum().item() / max(eigenvalues[:n_pos].sum().item(), 1e-12) * 100 if k2 > 0 else 0

            top_n = min(10, len(eigenvalues))
            print(f"[expand_S] MMC eigenvalues (top {top_n}):")
            evals_np = eigenvalues[:top_n].cpu().numpy()
            for i in range(0, top_n, 5):
                chunk = '  '.join(f'λ[{i+j}]={evals_np[i+j]:+.3e}' for j in range(5) if i+j < top_n)
                print(f"  {chunk}")
            print(f"  pos={n_pos}  k₂={k2}/{k2_max}  energy={retained_energy:.1f}%")

            if k2 == 0:
                print("[expand_S] No positive eigenvalues → skip expansion.")
                return 0, torch.empty(D, 0, device=device)

            # S_task = top-k₂ eigenvectors [D, k₂] (already orthonormal: U^T U = I)
            S_task = eigenvectors[:, :k2]

            # Verify S_old^T @ S_task ≈ 0
            cross_old = (S_old.T @ S_task).abs().max().item()
            print(f"[expand_S] max |S_old^T S_task| = {cross_old:.2e} (≈ 0)")
            if S_nuis is not None and S_nuis.shape[1] > 0:
                cross_nuis = (S_nuis.to(device).T @ S_task).abs().max().item()
                print(f"[expand_S] max |S_nuis^T S_task| = {cross_nuis:.2e} (≈ 0)")

            # Step 5: Concatenate
            S_expanded = torch.cat([S_old, S_task], dim=1)  # [D, k1 + k2]

            import torch.nn.utils.parametrize as P
            if P.is_parametrized(self, 'S'):
                P.remove_parametrizations(self, 'S', leave_parametrized=False)
            self.S = nn.Parameter(S_expanded)
            if not getattr(self.args, 'no_ortho', False):
                orthogonal(self, 'S')
            print(f"[expand_S] S expanded: [{D}, {k1}] → [{D}, {k1 + k2}], "
                  f"k₂ = {k2} (≤ W-1 = {k2_max}), MMC-LDA, "
                  f"{'S^T S ≈ I via Stiefel retraction.' if not getattr(self.args, 'no_ortho', False) else 'no orthogonal constraint (ablation).'}")

            # Step 6 (optional): extract per-session nuis subspace
            S_nuis_task = torch.empty(D, 0, device=device)
            if expand_nuis:
                # Residual after removing S_task directions:
                #   F_residual = F_clean - F_clean @ S_task @ S_task^T
                # with class-aware SVD → adaptive k_nuis via tau_nuis
                F_residual = F_clean - F_clean @ S_task @ S_task.T
                S_nuis_task = self._adaptive_svd(F_residual, labels, tau_nuis,
                                                   tag=f"S_nuis_s{k1//10}")
                # Cap nuis dims by k2: nuis shouldn't exceed task signal dims
                if S_nuis_task.shape[1] > k2:
                    S_nuis_task = S_nuis_task[:, :k2]
                    print(f"  S_nuis_task capped to k2={k2}")
                if S_nuis_task.shape[1] > 0:
                    print(f"[expand_S] S_nuis_task extracted: +{S_nuis_task.shape[1]} dims")

            return k2, S_nuis_task

    def extract_nuis_subspace(self, base_features, base_labels, tau_nuis=0.1):
        """
        Extract S_nuis from base-class residual features using class-aware SVD.
        """
        D = self.num_features
        device = self.S.device
        with torch.no_grad():
            F = base_features.to(device).float()
            S_old = self.S.data
            F_res = F - F @ S_old @ S_old.T
            return self._adaptive_svd(F_res, base_labels.to(device), tau_nuis, tag="S_nuis")

    def _adaptive_svd(self, F_res, labels, tau_nuis, tag="S_nuis"):
        """
        Class-aware SVD + adaptive k_nuis via tau_nuis threshold.

        Args:
            F_res:   [N, D] residual features (already filtered)
            labels:  [N]    class labels for class-aware scaling
            tau_nuis:      relative MSE threshold
            tag:            log prefix
        Returns:
            S_nuis: [D, k_nuis] orthonormal nuis subspace
        """
        D = F_res.shape[1]
        device = F_res.device

        # Class-aware scaling
        F_scaled = F_res.clone()
        unique_labels = torch.unique(labels.to(device))
        for c in unique_labels:
            mask = (labels.to(device) == c)
            if mask.sum() > 0:
                mu_c = F_res[mask].norm(dim=1).mean()
                if mu_c > 1e-8:
                    F_scaled[mask] = F_res[mask] / mu_c

        # SVD
        U, sigma, Vt = torch.linalg.svd(F_scaled.float(), full_matrices=False)
        sigma_sq = sigma ** 2
        M = len(sigma)
        total_energy = sigma_sq.sum().item()

        # Adaptive k_nuis via tau_nuis
        cumsum_rev = torch.flip(torch.cumsum(torch.flip(sigma_sq, [0]), dim=0), [0])
        rel_mse = torch.zeros(M + 1, device=cumsum_rev.device)
        rel_mse[:M] = cumsum_rev / max(total_energy, 1e-12)
        rel_mse[0] = 1.0
        k_nuis = int(torch.argmax((rel_mse <= tau_nuis).float()).item())
        retained = (1.0 - rel_mse[k_nuis].item()) * 100

        print(f"[{tag}] Class-aware SVD: {len(unique_labels)} classes, "
              f"τ={tau_nuis}, k_nuis={k_nuis}, "
              f"retained {retained:.1f}% energy, total={total_energy:.2f}")

        if k_nuis == 0:
            return torch.empty(D, 0, device=device)

        return Vt.T[:, :k_nuis]  # [D, k_nuis]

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
