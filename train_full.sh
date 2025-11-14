#!/bin/bash
source /home/inspur/anaconda3/bin/activate /home/inspur/anaconda3/envs/ly

CUDA_VISIBLE_DEVICES=3 nohup python main_train_cifar.py \
                                -T 2\
                                -lr 1e-1\
                                --seed 2012\
                                --dataset CIFAR100\
                                --b 256\
                                -weight_decay 5e-4\
                                --epochs 400\
                                --optimizer SGD\
                                --arch res19\
                                --log_dir ./log/CIFAR100_seed2012_full.log\
                                > nohup2.out 2>&1 &

CUDA_VISIBLE_DEVICES=5 nohup python main_train_cifar.py \
                                -T 2\
                                -lr 1e-1\
                                --seed 2032\
                                --dataset CIFAR100\
                                --b 256\
                                -weight_decay 5e-4\
                                --epochs 400\
                                --optimizer SGD\
                                --arch res19\
                                --log_dir ./log/CIFAR100_seed2032_full.log\
                                > nohup2.out 2>&1 &

CUDA_VISIBLE_DEVICES=7 nohup python main_train_cifar.py \
                                -T 2\
                                -lr 1e-1\
                                --seed 2022\
                                --dataset CIFAR100\
                                --b 256\
                                -weight_decay 5e-4\
                                --epochs 400\
                                --optimizer SGD\
                                --arch res19\
                                --log_dir ./log/CIFAR100_seed2022_full.log\
                                > nohup2.out 2>&1 &