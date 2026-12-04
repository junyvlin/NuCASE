import torch
import torch.nn.functional as F
from utils import identify_importance
import numpy as np
import copy
# from .helper import *
import timm


from models.clip import *
from models.loralib import *


class CLIP_MYNET(nn.Module):

    def __init__(self, args, mode=None,  style = "train"):
        super().__init__()

        self.mode = mode
        self.args = args


        if args.dataset == 'mini_imagenet':
            self.num_attributes = 512
            self.attribute_length = 331 #621
        if args.dataset == 'cifar100':
            self.num_attributes = 512
            self.attribute_length = 331
        if args.dataset == 'cub200':
            self.num_attributes = 1024
            self.attribute_length = 838


        self.prompt_length = self.num_attributes - self.attribute_length

        self.num_attributes = self.num_attributes

        self.attribute_set = True



        self.num_features = 512
        self.tfm_features = 768
        self.text_features = 512
        self.reduced_dim = 512



        self.clip_model, self.preprocess = clip.load(args.clip_backbone)
        self.tokenizer = clip.tokenize

        print('CLIP model loaded: ' + args.clip_backbone)

        if style == "val":
            self.model_finetuning = False
        else:
            self.model_finetuning = args.model_finetuning

        if self.model_finetuning == True:
            list_lora_layers = apply_lora(args, self.clip_model)
        mark_only_lora_as_trainable(self.clip_model)


        # self.print_model_parameters(self.clip_model)



        self.seen_classes = args.base_class

        class TextProjection(nn.Module):
            def __init__(self, text_dim, visual_dim):
                super().__init__()
                self.mlp = nn.Sequential(
                    nn.Linear(text_dim, text_dim * 2),
                    nn.ReLU(),
                    nn.Linear(text_dim * 2, visual_dim)
                )
            
            def forward(self, text_out):
                return self.mlp(text_out)

        self.image_outp = nn.Linear(self.num_features, self.num_features)
        nn.init.xavier_uniform_(self.image_outp.weight)
        self.image_outp.bias.data.fill_(0)

        self.text_outp = TextProjection(self.text_features, self.text_features)

        self.text_proj = nn.Linear(self.text_features, self.num_features)
        nn.init.xavier_uniform_(self.text_proj.weight)
        self.text_proj.bias.data.fill_(0)

        self.vit_layer_norm = nn.LayerNorm(self.num_features)
        self.attr_layer_norm = nn.LayerNorm(self.num_features)
        self.text_layer_norm = nn.LayerNorm(self.num_features)

        self.attribute_reservior = nn.Parameter(torch.randn(self.attribute_length, self.text_features))
        self.attribute_prompt = nn.Parameter(torch.randn(self.prompt_length , self.text_features))

        nn.init.uniform_(self.attribute_prompt, -1, 1)
        self.attribute_prompt.data = self.attribute_prompt.data/self.attribute_prompt.data.norm(dim=-1, keepdim=True)

        self.image_attribute_attention = ImageAttributeAttention(self.num_features, num_attributes = self.num_attributes, reduced_dim = self.reduced_dim, dropout=0.1)
        self.text_attribute_attention = TextAttributeAttention(self.num_features, num_attributes = self.num_attributes, reduced_dim = self.reduced_dim, dropout=0.1)
        

        self.register_buffer('embed_proto', torch.zeros(args.base_class, 1, self.num_features).half())
        self.register_buffer('fused_proto', torch.zeros(args.base_class, 1, self.num_features).half())
        self.register_buffer('cnel1_proto', torch.zeros(args.base_class, 1, self.num_features).half())
        self.register_buffer('cnel2_proto', torch.zeros(args.base_class, 1, self.num_features).half())
        self.embed_proto.requires_grad = False
        self.fused_proto.requires_grad = False
        self.cnel1_proto.requires_grad = False
        self.cnel2_proto.requires_grad = False
        

        # for name, p in self.clip_model.visual.named_parameters():
        #     if '11' in name or '10' in name:
        #         p.requires_grad = True
        # for name, p in self.clip_model.transformer.named_parameters():
        #     if '11' in name:
        #         p.requires_grad = True

        self.attribute_reservior.requires_grad = False
        self.attribute_prompt.requires_grad = True

        self.text_scale2 = None
        self.image_scale2 = None
        self.attn_weights1 = None
        self.attn_weights2 = None
        self.self_attn_weights1 = None
        self.self_attn_weights2 = None
        self.vit_attn_weight = None
    
    def update_seen_classes(self, new_classes):

        print('new classes for this session:\n', new_classes)
        self.mask = torch.zeros(self.args.num_classes,device='cuda')
        self.mask[:self.seen_classes]=-torch.inf
        self.seen_classes += len(new_classes)

    def forward(self, input):

        attribute_embedding = torch.cat([self.attribute_reservior.data.detach(), self.attribute_prompt], dim=0)
        if self.mode == 'text_encoder':
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                text_embeddings = self.clip_model.encode_text(input)
            text_features = text_embeddings/text_embeddings.norm(dim=-1, keepdim=True).float()


            if text_features.dim() == 2:
                text_features = text_features.unsqueeze(1)

            if self.attribute_set == False:
                return text_features, None, None, None
                
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                text_output, output1, output2, fused_output, scale2 = self.text_attribute_attention(attribute_embedding, text_features, self.text_proj)
                self.text_scale2 = scale2.detach().cpu().numpy()

            if self.args.cls_strategy == 'cosine':
                text_output = text_output/text_output.norm(dim=-1, keepdim=True)
                output1 = output1/output1.norm(dim=-1, keepdim=True)
                fused_output= fused_output/fused_output.norm(dim=-1, keepdim=True)
            return text_features.float(), output1.float(), output2.float(), fused_output.float()
            
        if self.mode == 'image_encoder':
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    image_features, image_tfm_features = self.clip_model.encode_image(input)
            image_features = image_features/image_features.norm(dim=-1, keepdim=True)

            if self.args.cls_strategy == 'cosine':
                image_features = image_features/image_features.norm(dim=-1, keepdim=True)

            if image_features.dim() == 2:
                image_features = image_features.unsqueeze(1)
                
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                image_output, output1, output2, fused_output, attn_weights1, attn_weights2, self_attn_weights1, self_attn_weights2, scale2 = self.image_attribute_attention(attribute_embedding, image_features, image_tfm_features, self.text_proj)
                # attn_weights1 = attn_weights1[:,0,:]
                # attn_weights2 = attn_weights2[:,:,0]
                # self.attn_weights1 = (attn_weights1/torch.norm(attn_weights1, p=1, dim=-1, keepdim=True)).detach().cpu().numpy()
                # self.attn_weights2 = (attn_weights2/torch.norm(attn_weights2, p=1, dim=-1, keepdim=True)).detach().cpu().numpy()
                # self.image_scale2 = scale2.detach().cpu().numpy()
                self.attn_weights1 = attn_weights1
                self.attn_weights2 = attn_weights2
                self.self_attn_weights1 = self_attn_weights1
                self.self_attn_weights2 = self_attn_weights2
                self.image_scale2 = scale2
            if self.args.cls_strategy == 'cosine':
                image_output = image_output/image_output.norm(dim=-1, keepdim=True)
                output1 = output1/output1.norm(dim=-1, keepdim=True)
                fused_output= fused_output/fused_output.norm(dim=-1, keepdim=True)
            
            return image_features.float(), output1.float(), output2.float(), fused_output.float()
        
    def print_model_parameters(model, trainable_only=False):
        """Print model parameter statistics."""
        total_params = 0
        trainable_params = 0
        
        print("\n" + "="*80)
        print(f"{'Parameter Name':<60} {'Shape':<20} {'Trainable':<10} {'Count':<12}")
        print("-"*80)
        
        for name, param in model.named_parameters():
            if not trainable_only or (trainable_only and param.requires_grad):
                param_count = param.numel()
                total_params += param_count
                if param.requires_grad:
                    trainable_params += param_count
                print(f"{name:<60} {str(list(param.shape)):<20} {str(param.requires_grad):<10} {param_count:<12,}")
        
        print("="*80)
        print(f"Total parameters: {total_params:,}")
        if trainable_only:
            print(f"Trainable parameters: {trainable_params:,} (shown)")
        else:
            print(f"Trainable parameters: {trainable_params:,}")
        print("="*80 + "\n")

class ImageAttributeAttention(nn.Module):
    def __init__(self, num_features, num_attributes, reduced_dim=128, dropout=0.1, num_prompt_tokens=10):
        """Attribute-guided attention for CLIP visual features."""
        super().__init__()
        self.text_features = num_features
        self.num_features = num_features
        self.reduced_dim = reduced_dim
        


        # self.attr_proj = nn.Linear(self.text_features, reduced_dim)

        self.vis_proj = nn.Linear(num_features, reduced_dim)
        self.vis_tfm_proj = nn.Linear(768, reduced_dim)
        self.out_proj1 = nn.Linear(reduced_dim, num_features)
        

        self.cross_attn1 = nn.MultiheadAttention(
            embed_dim=reduced_dim,
            num_heads=1,
            dropout=dropout,
            batch_first=True
        )
        

        self.self_attn1 = nn.MultiheadAttention(
            embed_dim=reduced_dim,
            num_heads=1,
            dropout=dropout,
            batch_first=True
        )
        

        self.out_proj2 = nn.Linear(reduced_dim, num_features)
        

        self.cross_attn2 = nn.MultiheadAttention(
            embed_dim=reduced_dim,
            num_heads=1,
            dropout=dropout,
            batch_first=True
        )
        

        self.self_attn2 = nn.MultiheadAttention(
            embed_dim=reduced_dim,
            num_heads=1,
            dropout=dropout,
            batch_first=True
        )
        

        self.fusion_proj = nn.Linear(2 * num_features, num_features)
        # self.fusion_ffn = nn.Sequential(

        #     nn.GELU(),
        #     nn.Dropout(dropout),

        #     nn.Dropout(dropout)
        # )
        

        self.norm_qk = nn.LayerNorm(reduced_dim)
        self.norm1_cross = nn.LayerNorm(reduced_dim)
        self.norm1_self = nn.LayerNorm(reduced_dim)
        self.norm2_cross = nn.LayerNorm(reduced_dim)
        self.norm2_self = nn.LayerNorm(reduced_dim)
        self.norm_fusion = nn.LayerNorm(num_features)
        

        self.dropout = nn.Dropout(dropout)


        self._init_weights()

    def _init_weights(self):

        # nn.init.xavier_uniform_(self.attr_proj.weight)
        # self.attr_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.vis_proj.weight)
        self.vis_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.out_proj1.weight)
        self.out_proj1.bias.data.fill_(0)
        

        nn.init.xavier_uniform_(self.out_proj2.weight)
        self.out_proj2.bias.data.fill_(0)

        nn.init.xavier_uniform_(self.fusion_proj.weight)
        self.fusion_proj.bias.data.fill_(0)
        

        # for layer in self.fusion_ffn:
        #     if hasattr(layer, 'weight') and hasattr(layer.weight, 'data'):
        #         nn.init.xavier_uniform_(layer.weight)
        #     if hasattr(layer, 'bias') and hasattr(layer.bias, 'data'):
        #         layer.bias.data.fill_(0)

    def forward(self, attribute_embedding, image_features, image_tfm_features, text_proj_layer):
        """Forward pass for visual attribute attention."""
        batch_size, _, num_features = image_features.shape
        attribute_embedding = attribute_embedding.expand(batch_size, -1, -1)
        _, attr_seq_len, _ = attribute_embedding.shape


        attr_proj = self.norm_qk(text_proj_layer(attribute_embedding))  # [batch, attr_seq_len, red_dim]
        vis_proj = self.norm_qk(self.vis_proj(image_features))  # [batch, 1, red_dim]
        vis_tfm_proj = self.norm_qk(self.vis_tfm_proj(image_tfm_features))

        # ================================

        # ================================
        

        attn_output1, attn_weights1 = self.cross_attn1(
            query=vis_tfm_proj,  # [batch, tfm_len, red_dim]
            key=attr_proj,   # [batch, attr_seq_len, red_dim]
            value=attr_proj, # [batch, attr_seq_len, red_dim]
            need_weights=True
        )

        attn_output1 = self.norm1_cross(attn_output1)
        

        self_attn_output1, self_attn_weights1 = self.self_attn1(
            query=attn_output1,
            key=attn_output1,
            value=attn_output1,
            need_weights=True
        )
        

        attn_output1 = self_attn_output1
        attn_output1 = self.norm1_self(attn_output1)


        attn_output1 = attn_output1[:,0,:].unsqueeze(1)
        

        eps = 1e-8
        attn_norm1 = torch.norm(attn_output1, p=2, dim=-1, keepdim=True).clamp(min=eps)
        vis_norm = torch.norm(vis_proj, p=2, dim=-1, keepdim=True).clamp(min=eps)

        scale1 = torch.bmm(attn_output1/attn_norm1,
                        (vis_proj/vis_norm).transpose(1, 2)) * (num_features ** 0.5) # [batch, 1, 1]
        output1 = self.out_proj1(scale1 * attn_output1 + vis_proj)  # [batch, 1, num_features]
        
        # ================================

        # ================================
        

        attn_output2, attn_weights2 = self.cross_attn2(
            query=attr_proj,  # [batch, attr_seq_len, red_dim]
            key=vis_tfm_proj,     # [batch, tfm_len, red_dim]
            value=vis_tfm_proj,   # [batch, tfm_len, red_dim]
            need_weights=True
        )
        
        attn_output2 = self.norm2_cross(attn_output2)
        

        self_attn_output2, self_attn_weights2 = self.self_attn2(
            query=attn_output2,
            key=attn_output2,
            value=attn_output2,
            need_weights=True
        )
        

        attn_output2 = self_attn_output2
        attn_output2 = self.norm2_self(attn_output2)

        

        eps = 1e-8
        attr_norm = torch.norm(attr_proj, p=2, dim=-1, keepdim=True).clamp(min=eps)

        scale2 = torch.matmul(vis_proj/vis_norm, (attr_proj/attr_norm).transpose(1, 2))
        scale2 = scale2/torch.norm(scale2, p=2, dim=-1, keepdim=True)
        scale2 = torch.softmax(scale2/0.01, dim=-1)
        

        output2 = self.out_proj2(torch.matmul(scale2, attn_output2))  # [batch, 1, num_features]
        scale2 = scale2.squeeze(1)

        
        # ================================

        # ================================

        

        combined_output = torch.cat([output1.squeeze(1), output2.squeeze(1)], dim=1)
        

        fused_output = self.fusion_proj(combined_output)  # [batch, num_features]


        fused_output = fused_output.unsqueeze(1)
        
        
        return vis_proj, output1, output2, fused_output, attn_weights1, attn_weights2, self_attn_weights1, self_attn_weights2, scale2  # [batch, 1, num_features]


class TextAttributeAttention(nn.Module):
    def __init__(self, num_features, num_attributes, reduced_dim=128, dropout=0.1):
        """Text-attribute cross-attention module."""
        super().__init__()
        self.text_features = num_features
        self.num_features = num_features
        self.reduced_dim = reduced_dim
        

        # self.attr_proj = nn.Linear(self.text_features, reduced_dim)
        # self.text_proj = nn.Linear(self.text_features, reduced_dim)
        self.out_proj1 = nn.Linear(reduced_dim, num_features)
        

        self.cross_attn1 = nn.MultiheadAttention(
            embed_dim=reduced_dim,
            num_heads=1,
            dropout=dropout,
            batch_first=True
        )
        

        self.out_proj2 = nn.Linear(reduced_dim, num_features)
        

        self.cross_attn2 = nn.MultiheadAttention(
            embed_dim=reduced_dim,
            num_heads=1,
            dropout=dropout,
            batch_first=True
        )
        

        # self.fusion_ffn = nn.Sequential(

        #     nn.GELU(),
        #     nn.Dropout(dropout),

        #     nn.Dropout(dropout)
        # )
        self.fusion_proj = nn.Linear(2 * num_features, num_features)
        

        self.norm_qk = nn.LayerNorm(reduced_dim)
        self.norm1_cross = nn.LayerNorm(reduced_dim)
        self.norm2_cross = nn.LayerNorm(reduced_dim)
        self.norm_fusion = nn.LayerNorm(num_features)
        

        self.dropout = nn.Dropout(dropout)
        

        self._init_weights()

    def _init_weights(self):

        # nn.init.xavier_uniform_(self.attr_proj.weight)
        # self.attr_proj.bias.data.fill_(0)
        # nn.init.xavier_uniform_(self.text_proj.weight)
        # self.text_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.out_proj1.weight)
        self.out_proj1.bias.data.fill_(0)
        

        nn.init.xavier_uniform_(self.out_proj2.weight)
        self.out_proj2.bias.data.fill_(0)

        nn.init.xavier_uniform_(self.fusion_proj.weight)
        self.fusion_proj.bias.data.fill_(0)
        

        # for layer in self.fusion_ffn:
        #     if hasattr(layer, 'weight') and hasattr(layer.weight, 'data'):
        #         nn.init.xavier_uniform_(layer.weight)
        #     if hasattr(layer, 'bias') and hasattr(layer.bias, 'data'):
        #         layer.bias.data.fill_(0)

    def forward(self, attribute_embedding, text_features, text_proj_layer):
        """Forward pass for text attribute attention."""
        batch_size, _, _ = text_features.shape
        attribute_embedding = attribute_embedding.expand(batch_size, -1, -1)
        _, attr_seq_len, _ = attribute_embedding.shape
        
        # ================================

        # ================================

        attr_proj = self.norm_qk(text_proj_layer(attribute_embedding))  # [batch, attr_seq_len, red_dim]
        text_proj = self.norm_qk(text_proj_layer(text_features))        # [batch, 1, red_dim]
        

        attn_output1, attn_weights1 = self.cross_attn1(
            query=text_proj,  # [batch, 1, red_dim]
            key=attr_proj,    # [batch, attr_seq_len, red_dim]
            value=attr_proj,  # [batch, attr_seq_len, red_dim]
            need_weights=True
        )
        

        attn_output1 = self.norm1_cross(attn_output1)
        

        eps = 1e-8
        attn_norm1 = torch.norm(attn_output1, p=2, dim=-1, keepdim=True).clamp(min=eps)
        text_norm = torch.norm(text_proj, p=2, dim=-1, keepdim=True).clamp(min=eps)
        
        scale1 = torch.bmm(attn_output1/attn_norm1, (text_proj/text_norm).transpose(1, 2)) * (self.num_features ** 0.5)   # [batch, 1, 1]
        output1 = self.out_proj1(scale1 * attn_output1 + text_proj)  # [batch, 1, num_features]
        
        # ================================

        # ================================
        

        attn_output2, attn_weights2 = self.cross_attn2(
            query=attr_proj,  # [batch, attr_seq_len, red_dim]
            key=text_proj,    # [batch, 1, red_dim]
            value=text_proj,  # [batch, 1, red_dim]
            need_weights=True
        )
        

        attn_output2 = self.norm2_cross(attn_output2)
        

        # scale2 = torch.bmm(attn_output2, attr_proj.transpose(1, 2))  # [batch, N, N]
        # scale2 = torch.diagonal(scale2, dim1=1, dim2=2)  # [batch, N]
        # scale2 = scale2/torch.norm(scale2, p=2, dim=-1, keepdim=True)
        # scale2 = torch.softmax(scale2/0.07, dim=-1)
        eps = 1e-8
        attr_norm = torch.norm(attr_proj, p=2, dim=-1, keepdim=True).clamp(min=eps)

        scale2 = torch.matmul(text_proj/text_norm, (attr_proj/attr_norm).transpose(1, 2))
        scale2 = scale2/torch.norm(scale2, p=2, dim=-1, keepdim=True)
        scale2 = torch.softmax(scale2/0.01, dim=-1)

        output2 = self.out_proj2(torch.matmul(scale2, attn_output2))  # [batch, 1, num_features]
        scale2 = scale2.squeeze(1)
        
        # output2 = self.out_proj2((scale2.unsqueeze(-1) * attn_output2).mean(dim = 1)).unsqueeze(1)  # [batch, num_features]
        
        # ================================

        # ================================

        

        combined_output = torch.cat([output1.squeeze(1), output2.squeeze(1)], dim=1)
        

        fused_output = self.fusion_proj(combined_output)  # [batch, num_features]
        
        

        fused_output = fused_output.unsqueeze(1)
        
        return text_proj, output1, output2, fused_output, scale2  # [batch, 1, num_features]
