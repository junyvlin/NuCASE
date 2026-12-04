import numpy as np
import torch
from dataloader.sampler import CategoriesSampler

def set_up_datasets(args):
    if args.dataset == 'cifar100':
        import dataloader.cifar100.cifar as Dataset
        args.base_class = 60
        args.num_classes = 100
        args.way = 5
        args.sessions = 9
    if args.dataset == 'cub200':
        import dataloader.cub200.cub200 as Dataset
        args.base_class = 100
        args.num_classes = 200
        args.way = 10
        args.sessions = 11
    if args.dataset == 'mini_imagenet':
        import dataloader.miniimagenet.miniimagenet as Dataset
        args.base_class = 60
        args.num_classes=100
        args.way = 5
        args.sessions = 9
    if args.dataset == 'imagenet_r':
        import dataloader.imagenet_r.imagenet_r as Dataset
        args.base_class = 100
        args.num_classes = 200
        args.way = 10
        args.sessions = 11  # 1 base + 10 incremental (each adds 10 classes)
    args.Dataset=Dataset
    return args

def get_dataloader(args,session):

    if session == 0:
        trainset, trainloader, testset, testloader, valset, valloader = get_base_dataloader(args)
    else:
        trainset, trainloader, testset, testloader, valset, valloader = get_new_dataloader(args, session)
    return trainset, trainloader, testset, testloader, valset, valloader

def get_base_dataloader(args, clip_trsf=None):
    
    txt_path = "data/index_list_{}shot/".format(args.shot) + args.dataset + "/session_" + str(0 + 1) + '.txt'
    class_index = np.arange(args.base_class)
    if args.dataset == 'cifar100':
        trainset = args.Dataset.CIFAR100(root=args.dataroot, train=True, download=True, transform=clip_trsf,
                                        index=class_index, base_sess=True, is_vit=args.vit, is_clip= False,
                                        shot=args.shot, way=args.way)
        testset = args.Dataset.CIFAR100(root=args.dataroot, train=False, download=False,
                                        index=class_index, base_sess=True, is_vit=args.vit, is_clip= False,
                                        shot=args.shot, way=args.way)
        valset = args.Dataset.CIFAR100(root=args.dataroot, train=True, download=True, transform=clip_trsf,
                                        index=class_index, base_sess=True, is_vit=args.vit, is_clip= False, val = True,
                                        shot=args.shot, way=args.way)
    if args.dataset == 'cub200':
        trainset = args.Dataset.CUB200(root=args.dataroot, train=True, index=class_index, base_sess=True)
        testset = args.Dataset.CUB200(root=args.dataroot, train=False, index=class_index)
        valset = args.Dataset.CUB200(root=args.dataroot, train=True, index=class_index, base_sess=True, val = True)

    if args.dataset == 'mini_imagenet':
        trainset = args.Dataset.MiniImageNet(root=args.dataroot, train=True,
                                             index=class_index, base_sess=True, is_clip=False)
        testset = args.Dataset.MiniImageNet(root=args.dataroot, train=False, index=class_index, is_clip=False)
        valset = args.Dataset.MiniImageNet(root=args.dataroot, train=True,
                                             index=class_index, base_sess=True, is_clip=False, val = True)

    if args.dataset == 'imagenet_r':
        trainset = args.Dataset.ImageNetR(root=args.dataroot, train=True,
                                          index=class_index, base_sess=True)
        testset = args.Dataset.ImageNetR(root=args.dataroot, train=False,
                                         index=class_index)
        valset = args.Dataset.ImageNetR(root=args.dataroot, train=True,
                                         index=class_index, base_sess=True, val=True)


    trainloader = torch.utils.data.DataLoader(dataset=trainset, batch_size=args.batch_size_base, shuffle=True, num_workers=4)
    testloader = torch.utils.data.DataLoader(dataset=testset, batch_size=args.test_batch_size, shuffle=False, num_workers=4)
    valloader = torch.utils.data.DataLoader(dataset=valset, batch_size=args.batch_size_base, shuffle=False, num_workers=4)

    return trainset, trainloader, testset, testloader, valset, valloader

def get_standard_data_loader(args):

    pass


def get_new_dataloader(args, session, clip_trsf=None):
    if args.dataset == 'imagenet_r':



        txt_path = "data/index_list_{}shot/imagenet-r/session_".format(args.shot) + str(session) + '.txt'
    else:
        txt_path = "data/index_list_{}shot/".format(args.shot) + args.dataset + "/session_" + str(session + 1) + '.txt'
    if args.dataset == 'cifar100':
        class_index = open(txt_path).read().splitlines()
        trainset = args.Dataset.CIFAR100(root=args.dataroot, train=True, download=False, transform=clip_trsf,
                                        index=class_index, base_sess=False,is_vit=args.vit, is_clip=False,
                                        shot=args.shot, way=args.way)
        valset = args.Dataset.CIFAR100(root=args.dataroot, train=True, download=False, transform=clip_trsf,
                                        index=class_index, base_sess=False,is_vit=args.vit, is_clip=False, val = True,
                                        shot=args.shot, way=args.way)
    if args.dataset == 'cub200':
        trainset = args.Dataset.CUB200(root=args.dataroot, train=True, index_path=txt_path)
        valset = args.Dataset.CUB200(root=args.dataroot, train=True, index_path=txt_path, val = True)
    if args.dataset == 'mini_imagenet':
        trainset = args.Dataset.MiniImageNet(root=args.dataroot, train=True,
                                       index_path=txt_path, is_clip=False)
        valset = args.Dataset.MiniImageNet(root=args.dataroot, train=True,
                                       index_path=txt_path, is_clip=False, val = True)
    if args.dataset == 'imagenet_r':
        trainset = args.Dataset.ImageNetR(root=args.dataroot, train=True,
                                          index_path=txt_path)
        valset = args.Dataset.ImageNetR(root=args.dataroot, train=True,
                                          index_path=txt_path, val=True)
    if args.batch_size_new == 0:
        batch_size_new = trainset.__len__()
        trainloader = torch.utils.data.DataLoader(dataset=trainset, batch_size=batch_size_new, shuffle=False,
                                                  num_workers=args.num_workers)
        valloader = torch.utils.data.DataLoader(dataset=valset, batch_size=batch_size_new, shuffle=False,
                                                  num_workers=args.num_workers)
    else:
        trainloader = torch.utils.data.DataLoader(dataset=trainset, batch_size=args.batch_size_new, shuffle=True,
                                                  num_workers=args.num_workers)
        valloader = torch.utils.data.DataLoader(dataset=valset, batch_size=args.batch_size_new, shuffle=True,
                                                  num_workers=args.num_workers)

    # test on all encountered classes
    class_new = get_session_classes(args, session)

    if args.dataset == 'cifar100':
        testset = args.Dataset.CIFAR100(root=args.dataroot, train=False, download=False, transform=clip_trsf,
                                        index=class_new, base_sess=False, is_vit=args.vit, is_clip=False,
                                        shot=args.shot, way=args.way)
    if args.dataset == 'cub200':
        testset = args.Dataset.CUB200(root=args.dataroot, train=False, index=class_new)

    if args.dataset == 'mini_imagenet':
        testset = args.Dataset.MiniImageNet(root=args.dataroot, train=False,
                                      index=class_new, is_clip=False)

    if args.dataset == 'imagenet_r':
        testset = args.Dataset.ImageNetR(root=args.dataroot, train=False,
                                         index=class_new)

    testloader = torch.utils.data.DataLoader(dataset=testset, batch_size=args.test_batch_size, shuffle=False,
                                             num_workers=args.num_workers)

    return trainset, trainloader, testset, testloader, valset, valloader

def get_session_classes(args,session):
    class_list=np.arange(args.base_class + session * args.way)
    return class_list

def get_base_dataloader_meta(args):
    txt_path = "data/index_list_{}shot/".format(args.shot) + args.dataset + "/session_" + str(0 + 1) + '.txt'
    class_index = np.arange(args.base_class)
    if args.dataset == 'cifar100':
        trainset = args.Dataset.CIFAR100(root=args.dataroot, train=True, download=True,
                                         index=class_index, base_sess=True,is_vit=args.vit, is_clip=False,
                                         shot=args.shot, way=args.way)
        testset = args.Dataset.CIFAR100(root=args.dataroot, train=False, download=False,
                                        index=class_index, base_sess=True,is_vit=args.vit, is_clip=False,
                                        shot=args.shot, way=args.way)

    if args.dataset == 'cub200':
        trainset = args.Dataset.CUB200(root=args.dataroot, train=True,
                                       index_path=txt_path, is_clip=False)
        testset = args.Dataset.CUB200(root=args.dataroot, train=False,
                                      index=class_index, is_clip=False)
    if args.dataset == 'mini_imagenet':
        trainset = args.Dataset.MiniImageNet(root=args.dataroot, train=True,
                                             index_path=txt_path, is_clip=False)
        testset = args.Dataset.MiniImageNet(root=args.dataroot, train=False,
                                            index=class_index, is_clip=False)

    if args.dataset == 'imagenet_r':
        trainset = args.Dataset.ImageNetR(root=args.dataroot, train=True,
                                          index_path=txt_path)
        testset = args.Dataset.ImageNetR(root=args.dataroot, train=False,
                                         index=class_index)


    # DataLoader(test_set, batch_sampler=sampler, num_workers=8, pin_memory=True)
    sampler = CategoriesSampler(trainset.targets, args.train_episode, args.episode_way,
                                args.episode_shot + args.episode_query)

    trainloader = torch.utils.data.DataLoader(dataset=trainset, batch_sampler=sampler, num_workers=args.num_workers)

    testloader = torch.utils.data.DataLoader(
        dataset=testset, batch_size=args.test_batch_size, shuffle=False, num_workers=args.num_workers)

    return trainset, trainloader, testloader