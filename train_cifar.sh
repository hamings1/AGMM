#!/bin/bash

CUDA_VISIBLE_DEVICES=2 nohup python main_train_cifar.py \
                                -T 2\
                                -lr 1e-1\
                                --seed 2002\
                                --dataset CIFAR10\
                                --b 128\
                                -weight_decay 5e-4\
                                --epochs 400\
                                --optimizer SGD\
                                --arch res19\
                                --log_dir ./log/CIFAR10.log\
                                > nohup2.out 2>&1 &

