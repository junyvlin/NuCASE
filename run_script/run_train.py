import os
import sys

seeds = [3]

project = 'base'
# dataset = 'mini_imagenet'
dataset = 'cifar100'
# dataset = 'cub200'

if dataset == 'cub200':
    lr_base = 5.00e-04
    lr_lora = 2.00e-04
    epochs_bases = [40]
    lambda_attr = 1.0000
    lambda_recon = 0.0000
    scale_value = 30.0
    tau_nuis = 0.1
    mmc_gamma = 1.0
    attr_num = 384

elif dataset == 'cifar100':
    lr_base = 5e-4
    lr_lora = 2e-5
    epochs_bases = [40]
    lambda_attr = 1.0
    lambda_recon = 0.0
    scale_value = 30.0
    tau_nuis = 0.5
    mmc_gamma = 1.0
    attr_num = 384

elif dataset == 'mini_imagenet':
    lr_base = 5e-4
    lr_lora = 2e-5
    epochs_bases = [40]
    lambda_attr = 1.0
    lambda_recon = 0.0
    scale_value = 30.0
    tau_nuis = 0.5
    mmc_gamma = 1.0
    attr_num = 384 



shot = 5  # 1, 3, 5, or 10
no_expand = False
no_expand_nuis = True
update_proto = False
margin = 0.2
margin2 = 0.0
temperature = 0.07
tau_attr = 0.1
lr_new = 2e-5
epochs_new = 0
milestones_list = ['20 30 45']

data_dir = './data'
gpu = "0"
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = gpu

ft_method = 'lora'       # 'lora' or 'prompt'
lora_layers = 0           # 0=all 12 layers, N=first N layers only
prompt_layers = 12        # number of layers to inject prompts (ft_method='prompt')
prompt_length = 5        # number of prompt tokens per layer (ft_method='prompt')

cls_strategy = 'cosine'
image_encoder = 'vit'


for seed in seeds:
    print("Pretraining -- Seed{}".format(seed))
    for i, epochs_base in enumerate(epochs_bases):
        os.system(
            'python train.py '
            '-project {} '
            '-dataset {} '
            '-base_mode ft_dot '
            '-new_mode avg_cos '
            '-gamma 0.1 '
            '-lr_base {} '
            '-lr_lora {} '
            '-lr_new {} '
            '-decay 0.0005 '
            '-epochs_base {} '
            '-epochs_new {} '
            '-schedule Cosine '
            '-milestones {} '
            '-gpu {} '
            '-start_session 0 '
            '-batch_size_base 256 '
            '-seed {} '
            '-vit '
            '-r 8 '
            '-attn_heads 4 '
            '-out {} '
            '-test_fq 10 '
            '-test_start_epoch 100 '
            '-cls_strategy {} '
            '-image_encoder {} '
            '-lambda_attr {} '
            '-lambda_recon {} '
            '-scale_value {} '
            '-margin {} '
            '-margin2 {} '
            '-temperature {} '
            '-tau_attr {} '
            '-attr_num {} '
            '-ft_method {} '
            '-lora_layers {} '
            '-prompt_layers {} '
            '-prompt_length {} '
            '-tau_nuis {} '
            '-mmc_gamma {} '
            '-vit_weights {} '
            '-shot {} '
            '{}'
            '{}'
            '{}'
            '-dataroot {}'.format(
                project, dataset, lr_base, lr_lora, lr_new, epochs_base, epochs_new,
                milestones_list[i], gpu, seed, 'NuCASE', cls_strategy,
                image_encoder,
                lambda_attr, lambda_recon, scale_value, margin, margin2,
                temperature, tau_attr, attr_num,
                ft_method, lora_layers, prompt_layers, prompt_length, tau_nuis, mmc_gamma,
                'in1k',
                shot,
                '-update_proto ' if update_proto else '',
                '-no_expand ' if no_expand else '',
                '-no_expand_nuis ' if no_expand_nuis else '',
                data_dir
            ))
