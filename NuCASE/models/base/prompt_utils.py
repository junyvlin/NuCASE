"""
Prompt Tuning for ViT: concatenate learnable prompts before self-attention
in selected layers, then discard them after attention.

Architecture (per selected layer):
  1. Prepend prompts to hidden_states  →  [prompts, CLS, patches]
  2. LayerNorm + Self-Attention on extended sequence
  3. Discard prompt tokens from attention output
  4. Residual (image tokens only) + MLP (standard)
"""

import torch
import torch.nn as nn


def create_prompts(num_layers, prompt_length, hidden_dim):
    """
    Create learnable prompt parameters.

    Args:
        num_layers:   number of layers to insert prompts into
        prompt_length: number of prompt tokens per layer
        hidden_dim:   ViT hidden dimension (768 for ViT-B)
    Returns:
        prompts: nn.Parameter [num_layers, prompt_length, hidden_dim]
    """
    prompts = nn.Parameter(torch.randn(num_layers, prompt_length, hidden_dim))
    nn.init.xavier_uniform_(prompts)
    return prompts


def forward_prompt_layer(layer, hidden_states, prompts):
    """
    Forward through one ViT layer with prompt injection.

    Args:
        layer:         ViTLayer module (layernorm_before, attention, layernorm_after, mlp)
        hidden_states: [B, N_img, D]  image tokens (CLS + patches)
        prompts:       [B, P, D]      prompt tokens for this layer
    Returns:
        hidden_states: [B, N_img, D]  updated image tokens (prompts discarded)
    """
    B, N_img, D = hidden_states.shape

    # 1. Prepend prompts: [prompts, CLS, patches]
    extended = torch.cat([prompts, hidden_states], dim=1)  # [B, P+N_img, D]

    # 2. LayerNorm + Self-Attention on extended sequence
    x = layer.layernorm_before(extended)
    x, _ = layer.attention(x)
    x = layer.dropout(x)

    # 3. Discard prompts, keep only image tokens
    x_img = x[:, prompts.shape[1]:, :]  # [B, N_img, D]

    # 4. Residual (image tokens only)
    x = hidden_states + x_img

    # 5. MLP (standard, on image tokens only)
    residual = x
    x = layer.layernorm_after(x)
    x = layer.mlp(x)
    x = layer.dropout(x)
    hidden_states = x + residual

    return hidden_states


def forward_vit_with_prompts(vit_model, pixel_values, prompts, prompt_layers):
    """
    Full ViT forward with prompt injection in the first `prompt_layers` layers.

    Args:
        vit_model:     ViTModel (has .embeddings, .layers, .layernorm)
        pixel_values:  [B, C, H, W]  input images
        prompts:       [prompt_layers, P, D]  learnable prompts
        prompt_layers: int, number of layers to inject prompts into (1-indexed)
    Returns:
        hidden_states: [B, N+1, D]  final hidden states (CLS + patches)
    """
    # Embeddings
    embedding_output = vit_model.embeddings(pixel_values)
    hidden_states = embedding_output  # [B, N+1, D]

    B = hidden_states.shape[0]

    for i, layer in enumerate(vit_model.layers):
        if i < prompt_layers:
            prompt_batch = prompts[i].unsqueeze(0).expand(B, -1, -1)  # [B, P, D]
            hidden_states = forward_prompt_layer(layer, hidden_states, prompt_batch)
        else:
            hidden_states = layer(hidden_states)

    # Final LayerNorm
    hidden_states = vit_model.layernorm(hidden_states)
    return hidden_states
