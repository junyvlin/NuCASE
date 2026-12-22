import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm

class DinoTeacher(nn.Module):
    def __init__(self, args, num_clusters=256, device='cuda', extract_layer_offset=2,
                 local_repo_path=None, 
                 local_weight_path=None,
                 vocabulary_info=None):
        """DINO teacher module for extracting attribute histograms."""
        super().__init__()
        self.args = args
        self.num_clusters = num_clusters
        device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.extract_layer_offset = extract_layer_offset


        self.attr_encoder = args.attr_encoder
        
        if self.attr_encoder == 'dino_v2_s':
            self.model_hub_name = 'dinov2_vits14'
            self.model_desc = "DINOv2 (Patch14)"
            default_repo = './local_models/dino/dinov2_repo'
            default_weight = './local_models/dino/dinov2_vits14_pretrain.pth'
        elif self.attr_encoder == 'dino_v3_s':
            self.model_hub_name = 'dinov3_vits16'
            self.model_desc = "DINOv3 (Patch16)"
            default_repo = './local_models/dino/dinov3_repo'
            default_weight = './local_models/dino/dinov3_vits16_pretrain.pth'
        else:
            raise ValueError(f"[-] Unsupported attr_encoder: {self.attr_encoder}")

        self.local_repo_path = local_repo_path or default_repo
        self.local_weight_path = local_weight_path or default_weight
        self.visual_model = None

        if vocabulary_info is not None and "vocabulary" in vocabulary_info:
            vocab_tensor = torch.tensor(vocabulary_info["vocabulary"], dtype=torch.float32, device=device)
            self.register_buffer('vocab_centers', vocab_tensor)
            print(f"[*] [Teacher] Loaded existing {self.model_desc} visual vocabulary: {self.vocab_centers.shape}")
        else:
            self.register_buffer('vocab_centers', torch.empty(0, device=device))

    @property
    def device(self):
        return self.vocab_centers.device

    def _get_visual_model(self):
        if self.visual_model is None:
            if not os.path.isfile(self.local_weight_path):
                raise FileNotFoundError(f"Weight file not found: {self.local_weight_path}")

            print(f"[*] [Teacher] Loading {self.model_desc} architecture and weights from local files...")
            model = torch.hub.load(
                self.local_repo_path, self.model_hub_name, source='local', pretrained=False
            )
            model.load_state_dict(torch.load(self.local_weight_path, map_location='cpu'))
            model.requires_grad_(False)
            self.visual_model = model.to(self.device)
        return self.visual_model.eval()

    def forward(self, x, temp=5.0):
        """Teacher forward pass with CLS-attention weighted aggregation."""
        if self.vocab_centers.numel() == 0:
            raise RuntimeError("Visual vocabulary is empty. Call build_and_save_vocabulary first.")

        visual_model = self._get_visual_model()
        with torch.no_grad():
            intermediate_output = visual_model.get_intermediate_layers(
                x, 
                n=self.extract_layer_offset, 
                return_class_token=True
            )
            patch_tokens, cls_token = intermediate_output[0]
            

            cls_token_expanded = cls_token.unsqueeze(1)
            sim = F.cosine_similarity(cls_token_expanded, patch_tokens, dim=-1) # [B, N]
            weights = F.softmax(sim * temp, dim=-1) # [B, N]
            

            dists = torch.cdist(patch_tokens, self.vocab_centers) # [B, N, K]
            assignments = torch.argmin(dists, dim=-1)  # [B, N]
            

            one_hot = F.one_hot(assignments, num_classes=self.num_clusters).float()
            weighted_one_hot = one_hot * weights.unsqueeze(-1)
            hist = weighted_one_hot.sum(dim=1)  # [B, K]
            

            h_attr = hist / (hist.sum(dim=-1, keepdim=True) + 1e-8)
            
        return h_attr

    def get_pseudo_labels(self, x, vit_grid_size=(14, 14), tau_dino=0.07):
        """
        Generate patch-level pseudo-label distribution from DINO teacher.

        Computes cosine similarity between DINO patch tokens and cluster centers C,
        applies temperature scaling and softmax to produce the target distribution Ã.

        If DINO patch resolution differs from ViT, bilinear interpolation aligns them.

        Args:
            x:             input images [B, C, H, W]
            vit_grid_size: (H, W) grid size of ViT patch tokens (e.g., (14, 14) for ViT-B/16 @ 224px)
            tau_dino:      temperature for softmax sharpening
        Returns:
            pseudo_labels: [B, N_vit, k] softmax-normalized target distribution Ã
        """
        if self.vocab_centers.numel() == 0:
            raise RuntimeError("Vocabulary is empty! Call build_and_save_vocabulary first.")

        visual_model = self._get_visual_model()
        with torch.no_grad():
            intermediate_output = visual_model.get_intermediate_layers(
                x, n=self.extract_layer_offset, return_class_token=False
            )
            F_patch_dino = intermediate_output[0]  # [B, N_dino, D_dino]

            B, N_dino, D_dino = F_patch_dino.shape

            # Determine DINO grid size (must match the pretrained patch size)
            # DINOv2_s: patch=14 → 16×16, DINOv3_s: patch=16 → 14×14
            dino_grid = int(N_dino ** 0.5)

            # If grid sizes differ, bilinear-interpolate to ViT resolution
            if dino_grid != vit_grid_size[0]:
                F_dino_spatial = F_patch_dino.transpose(1, 2).reshape(B, D_dino, dino_grid, dino_grid)
                F_dino_aligned = F.interpolate(
                    F_dino_spatial, size=vit_grid_size, mode='bilinear', align_corners=False
                )
                F_patch_dino = F_dino_aligned.reshape(B, D_dino, -1).transpose(1, 2)  # [B, N_vit, D_dino]

            # L2-normalize patch features and cluster centers for cosine similarity
            F_norm = F.normalize(F_patch_dino, p=2, dim=-1)           # [B, N, D_dino]
            C_norm = F.normalize(self.vocab_centers.float(), p=2, dim=1)  # [k, D_dino]

            # Cosine similarity → softmax over k clusters
            cos_sim = torch.matmul(F_norm, C_norm.T)                  # [B, N, k]
            pseudo_labels = F.softmax(cos_sim / tau_dino, dim=-1)     # [B, N, k]

        return pseudo_labels

    def get_target_vector(self, x, vit_grid_size=(14, 14), tau_dino=0.07, tau_spatial=1.0):
        """
        DINO teacher distillation targets.

        Returns spatially-aligned attribute logits and the spatial anchor dictionary
        M_dino (spatial softmax of attribute logits).

        Args:
            x:             input images [B, C, H, W]
            vit_grid_size: (H, W) grid of ViT patch tokens
            tau_dino:      temperature (unused in current version, kept for compat)
            tau_spatial:   temperature for spatial softmax
        Returns:
            K_dino_spatial: [B, N_main, k]  spatially-aligned attribute logits
            M_dino:         [B, N_main, k]  spatial anchor dictionary (detached)
        """
        if self.vocab_centers.numel() == 0:
            raise RuntimeError("Vocabulary is empty! Call build_and_save_vocabulary first.")

        visual_model = self._get_visual_model()
        with torch.no_grad():
            intermediate_output = visual_model.get_intermediate_layers(
                x, n=self.extract_layer_offset, return_class_token=False
            )
            patch_tokens = intermediate_output[0]  # [B, N_dino, D_dino]

            patch_norm = F.normalize(patch_tokens, p=2, dim=-1)
            C_norm = F.normalize(self.vocab_centers.float(), p=2, dim=1)

            K_attr = patch_norm @ C_norm.T                               # [B, N_dino, k]
            B_attn, N_dino, _ = patch_norm.shape

            # Bilinear-interpolate to ViT grid
            dino_grid = int(N_dino ** 0.5)
            if dino_grid != vit_grid_size[0]:
                K_2d = K_attr.reshape(B_attn, dino_grid, dino_grid, -1).permute(0, 3, 1, 2)
                K_2d = F.interpolate(K_2d, size=vit_grid_size,
                                     mode='bilinear', align_corners=False)
                K_dino_spatial = K_2d.reshape(B_attn, K_attr.shape[-1], -1).transpose(1, 2)
            else:
                K_dino_spatial = K_attr

            # Spatial anchor dictionary: M_dino = Softmax_N(K_dino / τ_spatial)
            M_dino = F.softmax(K_dino_spatial / tau_spatial, dim=1)     # [B, N, k]

        return K_dino_spatial.detach(), M_dino.detach()

    def extract_all_patch_tokens(self, dataloader):
        """Extract all patch tokens for KMeans clustering."""
        feature_layer = 11 - self.extract_layer_offset  # middle layer for features
        print(f"[*] Extracting patch tokens from layer {feature_layer}.")

        all_tokens = []
        all_labels = []

        visual_model = self._get_visual_model()
        with torch.no_grad():
            for images, labels in tqdm(dataloader, desc="Extracting Features"):
                images = images.to(self.device)
                # Only need feature_layer outputs
                all_outputs = visual_model.get_intermediate_layers(
                    images, n=feature_layer + 1, return_class_token=True, reshape=False)

                # Extract all patch features from the middle layer
                patch_feat, _ = all_outputs[feature_layer]   # [B, N_patches, D]
                B = images.shape[0]
                for b in range(B):
                    all_tokens.append(patch_feat[b].cpu().numpy())
                    all_labels.append(np.full(patch_feat.shape[1], labels[b].item()))

        full_token_matrix = np.concatenate(all_tokens, axis=0)
        full_label_array = np.concatenate(all_labels, axis=0)
        print(f"[*] Patch token extraction complete: {full_token_matrix.shape[0]} tokens.")
        return full_token_matrix, full_label_array

    def extract_cls_tokens(self, dataloader):
        """Extract one CLS token per image for class-attribute statistics."""
        print("[*] Extracting CLS tokens for class-attribute computation...")
        all_cls = []
        all_labels = []

        visual_model = self._get_visual_model()
        with torch.no_grad():
            for images, labels in tqdm(dataloader, desc="Extracting CLS"):
                images = images.to(self.device)
                intermediate_output = visual_model.get_intermediate_layers(
                    images, n=self.extract_layer_offset, return_class_token=True
                )
                _, cls_token = intermediate_output[0]   # [B, D]
                all_cls.append(cls_token.cpu().numpy())
                all_labels.append(labels.cpu().numpy())

        cls_matrix = np.concatenate(all_cls, axis=0)      # [N_images, D]
        label_array = np.concatenate(all_labels, axis=0)  # [N_images]
        print(f"[*] CLS token extraction complete: {cls_matrix.shape[0]} tokens.")
        return cls_matrix, label_array

    def build_and_save_vocabulary(self, dataloader, vocabulary_info, args, save=True,  
                                save_vocab_path="dino_visual_vocab.npy", 
                                save_attr_path="base_class_attributes.npy"):
        """Build the vocabulary, cache it, and load it when available."""
        

        real_vocab_path = f"checkpoint/Vocabulary_Info/{args.dataset}/{self.attr_encoder}_{self.num_clusters}_{save_vocab_path}"
        real_attr_path  = f"checkpoint/Vocabulary_Info/{args.dataset}/{self.attr_encoder}_{self.num_clusters}_{save_attr_path}"
        
        if os.path.exists(real_vocab_path) and os.path.exists(real_attr_path):
            try:
                print(f"[*] Found local {self.model_desc} cache. Checking dimensions...")
                loaded_vocab = np.load(real_vocab_path)
                loaded_attr = np.load(real_attr_path)
                
                if loaded_vocab.shape[0] == self.num_clusters and loaded_attr.shape[1] == self.num_clusters:
                    print("[*] Cache dimensions match. Loading cached vocabulary.")
                    vocabulary_info["vocabulary"] = loaded_vocab
                    vocabulary_info["class_attribute"] = loaded_attr
                    self.vocab_centers = torch.tensor(loaded_vocab).float().to(self.device)
                    # Use raw sparse class_attributes (L1-normalized, ReLU'ed, many zeros)
                    # — sharper direction for cosine alignment than softmax
                    self.class_attr_tensor = torch.tensor(loaded_attr, dtype=torch.float32)
                    print(f"[*] Loaded offline attribute dictionary (raw sparse): {self.class_attr_tensor.shape}")
                    return  
                else:
                    print("[*] Cache dimensions do not match. Recomputing vocabulary.")
            except Exception as e:
                print(f"[*] Cache read failed ({e}). Recomputing vocabulary.")

        print(f"[*] No usable {self.model_desc} cache found. Extracting all features...")
        # KMeans clustering on patch tokens (visual primitives)
        tokens, labels = self.extract_all_patch_tokens(dataloader)

        print(f"[*] Running MiniBatchKMeans with {self.num_clusters} clusters...")
        kmeans = MiniBatchKMeans(n_clusters=self.num_clusters, batch_size=4096, n_init='auto')
        kmeans.fit(tokens)
        vocab_centers = kmeans.cluster_centers_
        print(f"[*] Visual vocabulary generated: {vocab_centers.shape}.")

        # Extract CLS tokens for per-class attribute computation
        cls_tokens_all, cls_labels = self.extract_cls_tokens(dataloader)

        print("[*] Computing base-class attribute distribution (CLS-based sharpening)...")
        unique_classes = np.unique(cls_labels)
        max_class_id = int(np.max(unique_classes))
        class_attributes = np.zeros((max_class_id + 1, self.num_clusters))

        centers_norm = vocab_centers / (np.linalg.norm(vocab_centers, axis=1, keepdims=True) + 1e-8)

        # ── Per-class: mean CLS similarity + global baseline subtraction ──
        all_avg_sims = np.zeros((max_class_id + 1, self.num_clusters))
        for cls_idx in unique_classes:
            cls_mask = (cls_labels == cls_idx)
            cls_vecs = cls_tokens_all[cls_mask]                          # [M_c, D]
            cls_vecs_norm = cls_vecs / (np.linalg.norm(cls_vecs, axis=1, keepdims=True) + 1e-8)
            similarities = np.dot(cls_vecs_norm, centers_norm.T)        # [M_c, k]
            all_avg_sims[cls_idx] = similarities.mean(axis=0)           # [k]

        # Per-cluster global baseline
        global_baseline = all_avg_sims[unique_classes].mean(axis=0)

        for cls_idx in unique_classes:
            sharpened = np.maximum(0, all_avg_sims[cls_idx] - global_baseline)
            class_attributes[cls_idx] = sharpened / (np.linalg.norm(sharpened) + 1e-8)
            
        print(f"[*] Base-class attribute distribution generated: {class_attributes.shape}.")
        
        if save:
            os.makedirs(os.path.dirname(real_vocab_path), exist_ok=True)
            os.makedirs(os.path.dirname(real_attr_path), exist_ok=True)
            np.save(real_attr_path, class_attributes)
            np.save(real_vocab_path, vocab_centers)
            print(f"[*] Saved '{real_vocab_path}' and '{real_attr_path}'.")
            
        vocabulary_info["vocabulary"] = vocab_centers
        vocabulary_info["class_attribute"] = class_attributes

        # ---- Use raw sparse class_attributes (L1-normalized, ReLU'ed) ----
        # Sparse direction is sharper than softmax for cosine alignment
        self.class_attr_tensor = torch.tensor(class_attributes, dtype=torch.float32)
        print(f"[*] Attribute dictionary generated (raw sparse): {self.class_attr_tensor.shape}")

        print("\n" + "="*50)
        print(f"[*] {self.model_desc} soft-assignment base-class attribute statistics:")
        print(f"    - global max: {np.max(class_attributes):.4f}")
        print(f"    - global mean: {np.mean(class_attributes):.4f}")
        print(f"    - zero ratio: {(class_attributes == 0).mean() * 100:.2f}%")
        print(f"    - positive ratio: {(class_attributes > 0).mean() * 100:.2f}%")
        print("="*50 + "\n")

        self.vocab_centers = torch.tensor(vocab_centers).float().to(self.device)
