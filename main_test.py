import os
import argparse
import data_loaders
import torch
from torch.utils.data import DataLoader
# from models.resnet_models import *
# full precision
import torch.nn as nn
from models.resnet_models_bsnn import *
# from models.VGG_models import *
from functions import seed_all, get_logger
from utils.init import split_weights
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser(description='PyTorch BSNN')
parser.add_argument('-j',
                    '--workers',
                    default=16,
                    type=int,
                    metavar='N',
                    help='number of data loading workers (default: 16)')
parser.add_argument('--seed',
                    default=2002,
                    type=int,
                    metavar='S',
                    help='random seed (default: 3407)')
parser.add_argument('--epochs',
                    default=400,
                    type=int,
                    metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--b',
                    default=256,
                    type=int,
                    metavar='N',
                    help='mini-batch size (default: 256), this is the total '
                         'batch size of all GPUs on the current node when '
                         'using Data Parallel or Distributed Data Parallel')
parser.add_argument('-lr',
                    default=1e-1,
                    type=float,
                    metavar='LR',
                    help='initial learning rate',
                    dest='lr')
parser.add_argument('-weight_decay',
                    default=1e-4,
                    type=float,
                    metavar='LR',
                    help='initial weight decay rate',
                    )
parser.add_argument('-T',
                    default=2,
                    type=int,
                    metavar='N',
                    help='snn simulation time (default: 2)')
parser.add_argument('--dataset',
                    default='CIFAR100',
                    type=str,
                    help='dataset name',
                    choices=['CIFAR10', 'CIFAR100', 'ImageNet',"DVSCIFAR10","DVS128"])
parser.add_argument('--optimizer',
                    default='SGD',
                    type=str,
                    help='optimizer name',
                    choices=['SGD', 'Adam'])
parser.add_argument('--arch',
                    default='res19',
                    type=str,
                    help='model',
                    choices=['res19','res18'])
parser.add_argument('--log_dir',
                    default='./log/QuantConv.log',
                    type=str,
                    help='log dir for log'
                    )
args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = '0'

def loss_function(outputs,labels,criterion):
    T = outputs.size(1)
    Loss_es = 0
    for t in range(T):
        Loss_es += criterion(outputs[:, t, ...], labels)
    Loss_es = Loss_es / T 
    return  Loss_es 

def train(model, device, train_loader, criterion, optimizer, epoch, args):
    running_loss = 0
    model.train()
    total = 0
    correct = 0
    for i, (images, labels) in enumerate(train_loader):
        optimizer.zero_grad()
        labels = labels.to(device)
        images = images.cuda()
        outputs = model(images)
        mean_out = outputs.mean(1)
        loss = loss_function(outputs,labels,criterion)
        running_loss += loss.mean().item()
        loss.mean().backward()
        optimizer.step() 
        total += float(labels.size(0))
        _, predicted = mean_out.cpu().max(1)
        correct += float(predicted.eq(labels.cpu()).sum().item())
    return running_loss, 100 * correct / total

@torch.no_grad()
def test(model, test_loader, device):
    correct = 0
    total = 0
    model.eval()
    for batch_idx, (inputs, targets) in enumerate(test_loader):
        inputs = inputs.to(device)
        outputs = model(inputs)
        mean_out = outputs.mean(1)
        _, predicted = mean_out.cpu().max(1)
        total += float(targets.size(0))
        correct += float(predicted.eq(targets).sum().item())
        if batch_idx % 100 == 0:
            acc = 100. * float(correct) / float(total)
            print(batch_idx, len(test_loader), ' Acc: %.5f' % acc)
    final_acc = 100 * correct / total
    return final_acc

def load(net, model_file=None, data_parallel=False):
    if data_parallel: # the model is saved in data paralle mode
        net = torch.nn.DataParallel(net)

    if model_file:
        assert os.path.exists(model_file), model_file + " does not exist."
        stored = torch.load(model_file, map_location=lambda storage, loc: storage)
        if 'state_dict' in stored.keys():
            net.load_state_dict(stored['state_dict'])
        else:
            net.load_state_dict(stored)

    if data_parallel: # convert the model back to the single GPU version
        net = net.module

    net.eval()
    return net

if __name__ == '__main__':
    seed_all(args.seed)

    # build dataset
    if args.dataset == 'CIFAR10':
        trainset, testset = data_loaders.build_cifar(cutout=True,use_cifar10=True,download=True)
        num_classes = 10
        in_c = 3
    elif args.dataset == 'CIFAR100':
        trainset, testset = data_loaders.build_cifar(cutout=True,use_cifar10=False,download=True)
        num_classes = 100
        in_c = 3
    elif args.dataset == 'ImageNet':
        trainset, testset = data_loaders.build_imagenet()
        num_classes = 1000
        in_c = 3

    elif args.dataset == 'DVSCIFAR10':
        trainset, testset = data_loaders.build_dvscifar(T=args.T)
        in_c = 2
        num_classes = 10
    elif args.dataset == "DVS128":
        trainset, testset = data_loaders.build_dvs128(T=args.T)
        in_c = 2
        num_classes = 11

    
    train_loader = DataLoader(trainset, batch_size=args.b, shuffle=True, num_workers=args.workers, pin_memory=True)
    test_loader = DataLoader(testset, batch_size=args.b, shuffle=False, num_workers=args.workers, pin_memory=True)
    
    
    # build model
    if args.arch == 'res19':
        model = birealnet19(num_classes=num_classes,step=args.T,input_c=in_c)
    elif args.arch == 'res18':
        model = birealnet18(num_classes=num_classes,step=args.T,input_c=in_c)
    

    
    model.cuda()
    model = load(model, model_file='../../loss_landscape_pth/best_fp.pth')

    best_acc = 0
    best_epoch = 0
    dir_all = ['flip','log','pth','grad']
    for dir_ in dir_all:
        if not os.path.exists(dir_):
            os.makedirs(dir_)
    
    for epoch in range(args.epochs):
        facc = test(model, test_loader, device)
        # logger.info('Epoch:[{}/{}]\t Test acc={:.3f}'.format(epoch , args.epochs, facc ))
        print("facc",facc)
        if best_acc < facc:
            best_acc = facc
            best_epoch = epoch + 1
            # torch.save(model.module.state_dict(), './pth/best_quant.pth')
        # logger.info('Best Test acc={:.3f}'.format(best_acc))
        # print('\n')
        
