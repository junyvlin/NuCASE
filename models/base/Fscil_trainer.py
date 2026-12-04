from .base import Trainer
import os
import os.path as osp
import torch
import torch.nn as nn
import copy
from copy import deepcopy
import pandas as pd
import numpy as np
import time

from .helper_base import base_train, test, build_base_proto, print_model_parameters, extract_nuis_subspace
from .helper_inc import update_inc_proto
from .Dino_Teacher import DinoTeacher
from .VIT_Network import VIT_MYNET
from .ResNet_Network import RES_MYNET
from utils import *
from dataloader.data_utils import *


class FSCILTrainer(Trainer):
    def __init__(self, args):
        super().__init__(args)
        self.args = args
        self.set_save_path()

        self.args = set_up_datasets(self.args)

        # ------------------- Model initialization -------------------
        backbone = getattr(args, 'backbone', 'vit')
        if backbone == 'resnet':
            self.model = RES_MYNET(self.args)
        else:
            self.model = VIT_MYNET(self.args)
        self.dino_model = DinoTeacher(self.args, num_clusters=self.args.attr_num,
                                       device='cuda', extract_layer_offset=3)
        self.dino_model = self.dino_model.cuda()

        self.model = nn.DataParallel(self.model, list(range(self.args.num_gpu)))
        self.model = self.model.cuda()

        # ------------------- Prototype & query storage -------------------
        self.query_info = {}
        self.query_info["proto_embed"] = None
        self.query_info["proto_ema"] = None
        self.session_logs = []  # store per-session test logs for final report

        # ------------------- Load checkpoint if specified -------------------
        if self.args.model_dir is not None:
            print('Loading init parameters from: %s' % self.args.model_dir)
            self.best_model_dict = torch.load(self.args.model_dir)['params']
        else:
            print('random init params')
            if args.start_session > 0:
                print('WARNING: Random init weights for new sessions!')
            self.best_model_dict = deepcopy(self.model.state_dict())

        print("#" * 50)
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.init_params = sum(p.numel() for p in self.model.parameters())
        print('total parameters:', self.init_params)
        print('trainable parameters:', trainable_params)
        print("#" * 50)

    def get_optimizer_base(self):
        """Build optimizer with per-group learning rates.

        ViT: lora (lr_lora), S + other (lr_base)
        ResNet: backbone features (lr_res), S + other (lr_base)
        """
        lora_params = []
        backbone_params = []  # ResNet conv layers
        S_params = []
        other_params = []

        backbone_type = getattr(self.args, 'backbone', 'vit')

        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if backbone_type == 'resnet' and name.startswith('module.features'):
                    backbone_params.append(param)
                elif 'lora' in name:
                    lora_params.append(param)
                elif 'S' in name or 'parametrizations' in name:
                    S_params.append(param)
                else:
                    other_params.append(param)

        param_groups = []
        if backbone_params:
            lr_res = getattr(self.args, 'lr_res', 1e-3)
            param_groups.append({'params': backbone_params, 'lr': lr_res})
        if lora_params:
            param_groups.append({'params': lora_params, 'lr': self.args.lr_lora})
        param_groups.append({'params': S_params, 'lr': self.args.lr_base})
        param_groups.append({'params': other_params, 'lr': self.args.lr_base})

        optimizer = torch.optim.Adam(param_groups)

        if self.args.schedule == 'Step':
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=self.args.step, gamma=self.args.gamma)
        elif self.args.schedule == 'Milestone':
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=self.args.milestones,
                                                             gamma=self.args.gamma)
        elif self.args.schedule == 'Cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.args.epochs_base)

        return optimizer, scheduler

    def train(self):
        args = self.args
        t_start_time = time.time()

        result_list = [args]
        columns = ['num_session', 'acc', 'base_acc', 'new_acc', 'base_acc_given_new', 'new_acc_given_base']
        acc_df = pd.DataFrame(columns=columns)
        print("[Start Session: {}] [Sessions: {}]".format(args.start_session, args.sessions))

        # ------ Session 0: base test (skip training, load checkpoint) ------
        if args.start_session > 0 or args.epochs_base == 0:
            print("—————— Loading base model for evaluation ——————")
            session = 0
            train_set, trainloader, test_set, testloader, val_set, valloader = get_dataloader(self.args, session)
            if args.start_session > 0:
                self.inc_load_model(self.model)
                build_base_proto(valloader, self.model, self.query_info, args, load_proto=True)
                # Restore S_nuis from checkpoint buffer if available
                if hasattr(self.model.module, 'S_nuis_buffer') and \
                   self.model.module.S_nuis_buffer.shape[1] > 0:
                    S_nuis_buf = self.model.module.S_nuis_buffer
                    self.query_info["S_nuis"] = S_nuis_buf
                    self.query_info["k_nuis"] = S_nuis_buf.shape[1]
                    print(f"[*] Loaded accumulated S_nuis from checkpoint: "
                          f"{S_nuis_buf.shape[1]} dims")
                elif not getattr(args, 'no_expand', False):
                    print("\n" + "=" * 50)
                    print("[*] Extracting nuis subspace S_nuis from base residuals...")
                    print("=" * 50)
                    extract_nuis_subspace(self.model, valloader, self.query_info, args)
                    print("=" * 50 + "\n")
                else:
                    print("[*] no_expand=True, skipping S_nuis extraction.")
            else:
                self.dino_model.build_and_save_vocabulary(valloader, {}, self.args)
                build_base_proto(valloader, self.model, self.query_info, args)
            tsl, tsa, logs = test(self.model, test_set, testloader, -1, args, session, self.query_info)
            self.trlog['max_acc'][session] = float('%.3f' % (tsa * 100))
            self.session_logs.append(logs)

        # ------ Session loop (base + incremental) ------
        for session in range(args.start_session, args.sessions):
            train_set, trainloader, test_set, testloader, val_set, valloader = get_dataloader(self.args, session)
            print(f"Session: {session} — {len(train_set.targets)} training samples")

            # ==================== BASE SESSION (session == 0) ====================
            if session == 0 and args.epochs_base != 0:
                print_model_parameters(self.model, trainable_only=True)
                print('new classes for this session:\n', np.unique(train_set.targets))

                optimizer, scheduler = self.get_optimizer_base()

                # Build DINO vocabulary (cluster centers C)
                self.dino_model.build_and_save_vocabulary(valloader, {}, self.args)
                # Build base prototypes and compute OOD threshold τ
                build_base_proto(valloader, self.model, self.query_info, args)

                print("Base Embed Proto vector info:", self.query_info["proto_embed"].shape)
                print("[Base Session Training]")
                print("#" * 50)
                trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
                print('[Session {}] Trainable parameters: {}'.format(session, trainable_params))
                print("#" * 50)

                for epoch in range(args.epochs_base):
                    start_time = time.time()

                    tl, ta = base_train(
                        session, self.model, self.dino_model, trainloader,
                        optimizer, scheduler, epoch, self.query_info, args
                    )

                    # Periodic testing
                    if (epoch + 1) % args.test_fq == 0 or epoch >= args.test_start_epoch:
                        build_base_proto(valloader, self.model, self.query_info, args)
                        tsl, tsa, logs = test(self.model, test_set, testloader, epoch, args, session, self.query_info)

                        if (tsa * 100) >= self.trlog['max_acc'][session]:
                            self.trlog['max_acc'][session] = float('%.3f' % (tsa * 100))
                            self.trlog['max_acc_epoch'] = epoch
                            self.trlog['best_logs'] = logs  # store best epoch's detailed logs
                            save_model_dir = os.path.join(args.save_path, 'session' + str(session) + '_max_acc.pth')
                            torch.save(dict(params=self.model.state_dict()), save_model_dir)
                            self.best_model_dict = deepcopy(self.model.state_dict())
                            print('******** A better model is found! **********')
                            print('Saving model to :%s' % save_model_dir)
                        print('best epoch {}, best test acc={:.3f}'.format(self.trlog['max_acc_epoch'],
                                                                            self.trlog['max_acc'][session]))
                    else:
                        tsl = 0.0
                        tsa = 0.0

                    self.trlog['train_loss'].append(tl)
                    self.trlog['train_acc'].append(ta)
                    self.trlog['test_loss'].append(tsl)
                    self.trlog['test_acc'].append(tsa)
                    lrc = scheduler.get_last_lr()[0]
                    result_list.append(
                        'epoch:%03d,lr:%.6f,training_loss:%.5f,training_acc:%.5f,test_loss:%.5f,test_acc:%.5f' % (
                            epoch, lrc, tl, ta, tsl, tsa))
                    print('This epoch takes %d seconds' % (time.time() - start_time),
                          '\nstill need around %.2f mins to finish this session' % (
                                  (time.time() - start_time) * (args.epochs_base - epoch) / 60))
                    scheduler.step()

                result_list.append('Session {}, Test Best Epoch {},\nbest test Acc {:.4f}\n'.format(
                    session, self.trlog['max_acc_epoch'], self.trlog['max_acc'][session]))
                if 'best_logs' in self.trlog:
                    self.session_logs.append(self.trlog['best_logs'])
                save_model_dir = os.path.join(args.save_path, 'session' + str(session) + '_last_epoch.pth')
                torch.save(dict(params=self.model.state_dict()), save_model_dir)

                # ── Extract S_nuis scaffolding from base class residuals ──
                if not getattr(args, 'no_expand', False):
                    print("\n" + "=" * 50)
                    print("[*] Extracting nuis subspace S_nuis from base residuals...")
                    print("=" * 50)
                    self.model.load_state_dict(self.best_model_dict)
                    build_base_proto(valloader, self.model, self.query_info, args)
                    extract_nuis_subspace(self.model, valloader, self.query_info, args)
                    print("=" * 50 + "\n")
                else:
                    print("[*] no_expand=True, skipping S_nuis extraction.")

            # ==================== INCREMENTAL SESSIONS (session > 0) ====================
            elif session != 0:
                print("Incremental session: [%d]" % session)
                print("#" * 50)
                trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
                print('[Session {}] Trainable parameters: {}'.format(session, trainable_params))
                print("#" * 50)

                new_classes = np.unique(train_set.targets)
                self.model.module.update_seen_classes(new_classes)

                # Register novel-class residual prototypes (training-free)
                self.model.eval()
                trainloader.dataset.transform = testloader.dataset.transform
                update_inc_proto(valloader, self.model, self.query_info, None, args, session)
                self.model.eval()

                # Test without OOD routing
                tsl, tsa, logs = test(
                    self.model, test_set, testloader, -1, args, session, self.query_info
                )

                self.trlog['max_acc'][session] = float('%.3f' % (tsa * 100))
                self.session_logs.append(logs)
                save_model_dir = os.path.join(args.save_path, 'session' + str(session) + '_max_acc.pth')
                self.best_model_dict = deepcopy(self.model.state_dict())
                print('Saving model to :%s' % save_model_dir)
                print('  test acc={:.3f}'.format(self.trlog['max_acc'][session]))
                result_list.append('Session {}, test Acc {:.3f}\n'.format(session, self.trlog['max_acc'][session]))

        result_list.append('Base Session Best Epoch {}\n'.format(self.trlog['max_acc_epoch']))
        result_list.append(self.trlog['max_acc'])
        save_list_to_txt(os.path.join(args.save_path, 'results.txt'), result_list)

        t_end_time = time.time()
        total_time = (t_end_time - t_start_time) / 60

        # ── Detailed Final Report ──────────────────────────────────────────
        print("\n" + "=" * 75)
        print("  FINAL REPORT")
        print("=" * 75)
        print(f"  {'Session':<9} {'Overall':<10} {'Base':<10} {'New':<10} "
              f"{'Base|All':<10} {'New|All':<10}")
        print(f"  {'-'*9} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")

        all_acc = []
        for logs in self.session_logs:
            s = logs['num_session'] - 1
            all_acc.append(logs['acc'])
            print(f"  {s:<9} {logs['acc']*100:<10.2f} {logs['base_acc']*100:<10.2f} "
                  f"{logs['new_acc']*100:<10.2f} {logs['base_acc_given_new']*100:<10.2f} "
                  f"{logs['new_acc_given_base']*100:<10.2f}")

        print(f"  {'-'*9} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
        avg_acc = np.mean(all_acc) if all_acc else 0

        print(f"  {'Avg':<9} {avg_acc*100:<10.2f}")

        # Harmonic mean (FSCIL standard metric)
        if len(all_acc) > 0:
            hm = len(all_acc) / sum(1.0 / a for a in all_acc)
            print(f"  {'HM':<9} {hm*100:<10.2f}")

        # Incremental average (session 1 onwards, excluding base session 0)
        inc_acc_list = all_acc[1:] if len(all_acc) > 1 else []
        if inc_acc_list:
            inc_avg = np.mean(inc_acc_list)
            inc_hm = len(inc_acc_list) / sum(1.0 / a for a in inc_acc_list)
            print(f"  {'Inc Avg':<9} {inc_avg*100:<10.2f}")
            print(f"  {'Inc HM':<9} {inc_hm*100:<10.2f}")

        print(f"\n  Best base epoch: {self.trlog['max_acc_epoch']}")
        print(f"  Total time: {total_time:.2f} mins")
        print("=" * 75)
        # Machine-parseable summary line for tuning scripts
        ses_acc_str = ' '.join(f'{a:.4f}' for a in all_acc)
        inc_avg_str = f'  INC_AVG: {inc_avg:.4f}' if inc_acc_list else ''
        print(f"SES_ACC: {ses_acc_str}  AVG_ACC: {avg_acc:.4f}{inc_avg_str}\n")

        end_params = sum(p.numel() for p in self.model.module.parameters())
        print('[Begin] Total parameters: {}'.format(self.init_params))
        print('[END] Total parameters: {}'.format(end_params))

    def set_save_path(self):
        mode = self.args.base_mode + '-' + self.args.new_mode
        if not self.args.not_data_init:
            mode = mode + '-' + 'data_init'

        self.args.save_path = '%s/' % self.args.dataset
        if self.args.vit:
            self.args.save_path = self.args.save_path + '%s/' % (self.args.project + '_ViT_NuCASE')
        else:
            self.args.save_path = self.args.save_path + '%s/' % self.args.project

        self.args.save_path = self.args.save_path + '%s-start_%d/' % (mode, self.args.start_session)
        if self.args.schedule == 'Milestone':
            mile_stone = str(self.args.milestones).replace(" ", "").replace(',', '_')[1:-1]
            self.args.save_path = self.args.save_path + 'Epo_%d-Lr_%.4f-MS_%s-Gam_%.2f-Bs_%d-Mom_%.2f-Wd_%.5f-seed_%d' % (
                self.args.epochs_base, self.args.lr_base, mile_stone, self.args.gamma, self.args.batch_size_base,
                self.args.momentum, self.args.decay, self.args.seed)
        elif self.args.schedule == 'Step':
            self.args.save_path = self.args.save_path + 'Epo_%d-Lr_%.4f-Step_%d-Gam_%.2f-Bs_%d-Mom_%.2f-Wd_%.5f-seed_%d' % (
                self.args.epochs_base, self.args.lr_base, self.args.step, self.args.gamma, self.args.batch_size_base,
                self.args.momentum, self.args.decay, self.args.seed)
        else:
            self.args.save_path = self.args.save_path + 'Epo_%d-Lr_%.4f-COS_%d-Gam_%.2f-Bs_%d-Mom_%.2f-Wd_%.5f-seed_%d' % (
                self.args.epochs_base, self.args.lr_base, self.args.step, self.args.gamma, self.args.batch_size_base,
                self.args.momentum, self.args.decay, self.args.seed)
        if 'cos' in mode:
            self.args.save_path = self.args.save_path + '-T_%.2f' % (self.args.temperature)

        if 'ft' in self.args.new_mode:
            self.args.save_path = self.args.save_path + '-ftLR_%.3f-ftEpoch_%d' % (
                self.args.lr_new, self.args.epochs_new)

        if self.args.debug:
            self.args.save_path = os.path.join('debug', self.args.save_path)

        self.args.save_path = os.path.join(f'checkpoint/{self.args.out}', self.args.save_path)
        ensure_path(self.args.save_path)
        return None

    def inc_load_model(self, model):
        """Load base-session checkpoint for incremental start."""
        if self.args.model_load_path is None:
            load_model_dir = os.path.join(self.args.save_path, 'session' + str(0) + '_max_acc.pth')
        else:
            load_model_dir = self.args.model_load_path
        saved_state = torch.load(load_model_dir)
        try:
            missing_keys, unexpected_keys = self.model.load_state_dict(
                saved_state['params'], strict=True
            )
            if missing_keys:
                print(f"Missing keys: {missing_keys}")
            if unexpected_keys:
                print(f"Unexpected keys: {unexpected_keys}")
        except RuntimeError as e:
            print(f"Load failed: {e}")
        print(f"Successfully loaded model from {load_model_dir}")
