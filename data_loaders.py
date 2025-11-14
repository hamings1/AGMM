import math
import torch
import random
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import CIFAR10, CIFAR100, ImageFolder, MNIST
import warnings
import os
import torchvision
from os import listdir
import numpy as np
import time
from os.path import isfile, join
from utils.autoaugment import Cutout,CIFAR10Policy
from spikingjelly.datasets.dvs128_gesture import DVS128Gesture
from spikingjelly.datasets import cifar10_dvs
from torchvision.datasets import DatasetFolder
from spikingjelly.datasets.cifar10_dvs import CIFAR10DVS
import spikingjelly.datasets
import PIL

warnings.filterwarnings('ignore')

def build_cifar(cutout=False, use_cifar10=True, download=False):
    aug = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), CIFAR10Policy()]
    aug.append(transforms.ToTensor())
    def to_half(x):
        return x.half()
    aug.append(transforms.Lambda(to_half))
    if cutout:
        aug.append(Cutout(n_holes=1, length=16))

    if use_cifar10:
        aug.append(
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)), )
        transform_train = transforms.Compose(aug)
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        train_dataset = CIFAR10(root='/data/dataset/CIFAR10/',
                                train=True, download=download, transform=transform_train)
        val_dataset = CIFAR10(root='/data/dataset/CIFAR10/',
                              train=False, download=download, transform=transform_test)

    else:
        aug.append(
            transforms.Normalize(
                (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        )
        transform_train = transforms.Compose(aug)
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        ])
        train_dataset = CIFAR100(root='/data/dataset/CIFAR100/',
                                 train=True, download=download, transform=transform_train)
        val_dataset = CIFAR100(root='/data/dataset/CIFAR100/',
                               train=False, download=download, transform=transform_test)

    return train_dataset, val_dataset

def build_mnist(download=False):
    train_dataset = MNIST(root='./raw/',
                             train=True, download=download, transform=transforms.ToTensor())
    val_dataset = MNIST(root='./raw/',
                           train=False, download=download, transform=transforms.ToTensor())
    return train_dataset, val_dataset

def build_dvscifar(path='/data/dataset/CIFAR10DVS', T=10):

    train_path = path + '/train/Train' + str(T)
    test_path = path + '/test/Test' + str(T)

    if os.path.exists(train_path) and os.path.exists(test_path):
        trainset = torch.load(train_path)
        testset = torch.load(test_path)
        print('Load DVSCIFAR10 success')

    else:
        dataset = CIFAR10DVS(root=path, data_type='frame', frames_number=T, split_by='number')
        trainset, testset = spikingjelly.datasets.split_to_train_test_set(train_ratio=0.9, origin_dataset=dataset,
                                                                 num_classes=10)
        trainset, testset = packaging_class(trainset, trans_t), packaging_class(testset, trans)

        torch.save(trainset, train_path)
        torch.save(testset, test_path)

    return trainset, testset

def build_imagenet():
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    # root = '/xiaoyc/datasets/ImageNet2012/'
    root = '/data/dataset/ImageNet/'
    train_root = os.path.join(root,'train')
    val_root = os.path.join(root,'val')
    train_dataset = ImageFolder(
        train_root,
        transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
    )
    val_dataset = ImageFolder(
        val_root,
        transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ])
    )
    return train_dataset, val_dataset

def build_dvs128(path='/data/dataset/DVS128Gesture/', T=10):
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(128, scale=(0.6, 1.0), interpolation=PIL.Image.NEAREST),
        transforms.Resize(size=(48, 48)),
        # transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(degrees=30),
        spikingjelly.datasets.RandomTemporalDelete(T_remain=T, batch_first=False),
    ])
    transform_test = transforms.Compose([
        transforms.Resize(size=(48, 48)),
    ])
    train_set = DVS128Gesture(root=path, train=True, data_type='frame', frames_number=T, split_by='number')
    test_set = DVS128Gesture(root=path, train=False, data_type='frame', frames_number=T, split_by='number')

    trainset, testset = packaging_class(train_set, transform_train), packaging_class(test_set, transform_test)
    return trainset, testset

class packaging_class(torch.utils.data.Dataset):
    def __init__(self, dataset, transform=None):
        self.transform = transform
        self.dataset = dataset

    def __getitem__(self, index):
        data, label = self.dataset[index]
        data = torch.FloatTensor(data)
        if self.transform:
            data = self.transform(data)

        return data, label

    def __len__(self):
        return len(self.dataset)

class Cutout_DVS(object):
    """增加椒盐噪声
    Args:
        snr （float）: Signal Noise Rate
        p (float): 概率值，依概率执行该操作
    """

    def __init__(self, max_length=8):
        self.max_length = max_length

    def __call__(self, data):
        # Define the most occuring variables
        length = random.randint(1, self.max_length)
        event_height = data.shape[2]
        ceil_int = math.ceil(length / 2)
        center = (random.randint(ceil_int, event_height - ceil_int), random.randint(ceil_int, event_height - ceil_int))
        data[:, :, center[0]:center[0] + length, center[1]:center[1] + length] = 0
        return data

def trans_t(data):
    # print(data.shape)
    # exit(0)
    data = transforms.RandomResizedCrop(128, scale=(0.7, 1.0), interpolation=PIL.Image.NEAREST)(data)
    resize = transforms.Resize(size=(48, 48))  # 48 48
    data = resize(data).float()
    flip = np.random.random() > 0.5
    if flip:
        data = torch.flip(data, dims=(3,))
    data = function_nda(data)
    return data.float()

def function_nda(data, M=1, N=2):
    c = 15 * N
    rotate_tf = torchvision.transforms.RandomRotation(degrees=c)
    # e = 8 * N
    cutout_tf = Cutout_DVS()

    def roll(data, N=1):
        a = N * 2 + 1
        off1 = np.random.randint(-a, a + 1)
        off2 = np.random.randint(-a, a + 1)
        return torch.roll(data, shifts=(off1, off2), dims=(2, 3))

    def rotate(data, N):
        return rotate_tf(data)

    def cutout(data, N):
        return cutout_tf(data)

    transforms_list = [roll, rotate, cutout]
    sampled_ops = np.random.choice(transforms_list, M)
    for op in sampled_ops:
        data = op(data, N)
    return data

def trans(data):
    resize = transforms.Resize(size=(48, 48))  # 48 48
    data = resize(data).float()
    return data.float()



if __name__ == '__main__':
    train_set, test_set = build_mnist(download=True)
