import os
import argparse
import data_loaders
import torch
from torch.utils.data import DataLoader
# from models.resnet_models import *
# full precision
import torch.nn as nn
from models.resnet_models_bsnn import *
# from models.resnet_models_full import *
from models.VGG_models import *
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
                    default=2012,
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
                    default=5e-4,
                    type=float,
                    metavar='LR',
                    help='initial weight decay rate',
                    )
parser.add_argument('-T',
                    default=1,
                    type=int,
                    metavar='N',
                    help='snn simulation time (default: 2)')
parser.add_argument('--dataset',
                    default='CIFAR10',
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
os.environ["CUDA_VISIBLE_DEVICES"] = '1'

def grad_distribution(model, epoch):
    all_grads = torch.tensor([])
    for name, module in model.named_modules():
        if isinstance(module, QuantConv2d):
            QuantConv_grad = module.weight.grad.clone().view(-1).cpu()
            all_grads = torch.cat((all_grads, QuantConv_grad),dim=0)
    plt.figure(figsize=(12, 6))
    plt.plot(range(len(all_grads)), all_grads, marker='o', linestyle='-', color='blue', markersize=2)
    plt.title('Weight Gradients Distribution')
    plt.xlabel('Index')
    plt.ylabel('Gradient Value')
    if args.optimizer == 'SGD':
        plt.savefig(f"./grad/grad_resnet18_lr_neuron_dup{epoch+1}'.png")
    elif args.optimizer == 'Adam':
        plt.savefig(f"./grad/grad_resnet18_lr_neuron_dup{epoch+1}.png")

def get_conv_weights(model):
    weights = []
    for name, param in model.named_parameters():
        if 'conv' in name and 'weight' in name:
            weights.append(param.data.clone())
    return weights

def count_weight_flips(weight1, weight2):
    binary_weight1 = (weight1 >= 0).float()
    binary_weight2 = (weight2 >= 0).float()
    flips = torch.sum(binary_weight1 != binary_weight2)
    return flips.item()

def count_conv_parameters(model):
    conv_params = []
    for name, param in model.named_parameters():
        if 'conv' in name and 'weight' in name:
            conv_params.append(param.numel())
    return conv_params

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
        # loss = criterion(mean_out,labels)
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
    # if args.arch == 'res19':
    #     model = birealnet19(num_classes=num_classes,step=args.T,input_c=in_c)
    # elif args.arch == 'res18':
    #     model = birealnet18(num_classes=num_classes,step=args.T,input_c=in_c)
    model = VGG11_BSNN(num_classes=num_classes,step=args.T,input_c=in_c)
    # model = birealnet18(num_classes=num_classes,step=args.T,input_c=in_c)
    model.cuda()
    model = nn.DataParallel(model)

    criterion = nn.CrossEntropyLoss().cuda()
    parameters = split_weights(model)
    if args.optimizer == 'SGD':
        optimizer = torch.optim.SGD(params=parameters, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    elif args.optimizer == 'Adam':
        optimizer = torch.optim.Adam(params=parameters, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, eta_min=0, T_max=args.epochs)

    best_acc = 0
    best_epoch = 0
    dir_all = ['log','pth']
    for dir_ in dir_all:
        if not os.path.exists(dir_):
            os.makedirs(dir_)
    logger = get_logger(args.log_dir)
    logger.info('start training!')
    device_ids = model.device_ids
    # print(f"your model on {device_ids}")
    
    
    logger.info('optimizer:{0} batch:{1} epochs:{2} time-step:{3} dataset:{4}'.format(optimizer, args.b, args.epochs, args.T,args.dataset ))
    
    for epoch in range(args.epochs):
        # model.module.update_kt(epoch,args.epochs)
        loss, acc = train(model, device, train_loader, criterion, optimizer, epoch, args)
        logger.info('Epoch:[{}/{}]\t loss={:.5f}\t acc={:.3f}'.format(epoch , args.epochs, loss, acc ))
        scheduler.step()
        facc = test(model, test_loader, device)
        logger.info('Epoch:[{}/{}]\t Test acc={:.3f}'.format(epoch , args.epochs, facc ))

        if best_acc < facc:
            best_acc = facc
            best_epoch = epoch + 1
            torch.save(model.module.state_dict(), './pth/best_quant.pth')
        if (epoch+1) % 50==0:
            torch.save(model.module.state_dict(), './pth/'+'epoch_'+str(epoch)+'quant.pth')
        if epoch == 0:
            torch.save(model.module.state_dict(), './pth/'+'epoch_'+str(epoch)+'quant.pth')
    
        
        logger.info('Best Test acc={:.3f}'.format(best_acc))
        print('\n')
        
