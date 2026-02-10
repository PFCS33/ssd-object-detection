import os
import random
import numpy as np

import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.utils.data
import torchvision.datasets as dset
import torchvision.transforms as transforms
import torchvision.utils as vutils
from torch.autograd import Variable
import torch.nn.functional as F


def SSD_loss(pred_confidence, pred_box, ann_confidence, ann_box):
    # input:
    # pred_confidence -- the predicted class labels from SSD, [batch_size, num_of_boxes, num_of_classes]
    # pred_box        -- the predicted bounding boxes from SSD, [batch_size, num_of_boxes, 4]
    # ann_confidence  -- the ground truth class labels, [batch_size, num_of_boxes, num_of_classes]
    # ann_box         -- the ground truth bounding boxes, [batch_size, num_of_boxes, 4]
    #
    # output:
    # loss -- a single number for the value of the loss function, [1]

    # reshape input
    class_num = pred_confidence.shape[-1]
    pred_confidence = pred_confidence.reshape(-1, class_num)
    pred_box = pred_box.reshape(-1, 4)
    ann_confidence = ann_confidence.reshape(-1, class_num)
    ann_box = ann_box.reshape(-1, 4)
    # gt labels
    ann_class = torch.argmax(ann_confidence, dim=-1)
    # get indicies
    obj_indices = torch.where(ann_class != 3)[0]
    bg_indices = torch.where(ann_class == 3)[0]
    # calc loss
    loss_cls = F.cross_entropy(
        pred_confidence[obj_indices], ann_class[obj_indices]
    ) + 1.0 * F.cross_entropy(pred_confidence[bg_indices], ann_class[bg_indices])
    # bce
    # loss_cls = F.binary_cross_entropy_with_logits(
    #     pred_confidence[obj_indices],
    #     ann_confidence[obj_indices].float()
    # ) + 3.0 * F.binary_cross_entropy_with_logits(
    #     pred_confidence[bg_indices],
    #     ann_confidence[bg_indices].float()
    # )

    loss_bbox = F.smooth_l1_loss(pred_box[obj_indices], ann_box[obj_indices])
    loss = loss_cls + 2 * loss_bbox
    return loss


class ConvBlock(nn.Module):
    def __init__(self, in_channel, out_channel, bias=True, **kwargs):
        # in_channel: input channels of the convolution layer
        # out_channel: output channels of the convolution layer
        # kwargs: contains kernel size, stride, padding
        super(ConvBlock, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channel, out_channels=out_channel, bias=bias, **kwargs
            ),
            nn.BatchNorm2d(num_features=out_channel),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.model(x)


class SSDBackbone(nn.Module):
    def __init__(self):
        super(SSDBackbone, self).__init__()
        self.model = nn.Sequential(
            ConvBlock(3, 64, kernel_size=3, stride=2, padding=1),
            ConvBlock(64, 64, kernel_size=3, stride=1, padding=1),
            ConvBlock(64, 64, kernel_size=3, stride=1, padding=1),
            ConvBlock(64, 128, kernel_size=3, stride=2, padding=1),
            ConvBlock(128, 128, kernel_size=3, stride=1, padding=1),
            ConvBlock(128, 128, kernel_size=3, stride=1, padding=1),
            ConvBlock(128, 256, kernel_size=3, stride=2, padding=1),
            ConvBlock(256, 256, kernel_size=3, stride=1, padding=1),
            ConvBlock(256, 256, kernel_size=3, stride=1, padding=1),
            ConvBlock(256, 512, kernel_size=3, stride=2, padding=1),
            ConvBlock(512, 512, kernel_size=3, stride=1, padding=1),
            ConvBlock(512, 512, kernel_size=3, stride=1, padding=1),
            ConvBlock(512, 256, kernel_size=3, stride=2, padding=1),
        )

    def forward(self, x):
        return self.model(x)


class SSD(nn.Module):
    def __init__(self, class_num):
        super(SSD, self).__init__()

        self.class_num = class_num  # num_of_classes, in this assignment, 4: cat, dog, person, background
        self.backbone = SSDBackbone()
        # 10 * 10
        self.output10_bbox = nn.Conv2d(256, 16, kernel_size=3, stride=1, padding=1)
        self.output10_conf = nn.Conv2d(
            256, 4 * self.class_num, kernel_size=3, stride=1, padding=1
        )
        # 5 * 5
        self.block5_1 = ConvBlock(256, 256, kernel_size=1, stride=1, padding=0)
        self.block5_2 = ConvBlock(256, 256, kernel_size=3, stride=2, padding=1)
        self.output5_bbox = nn.Conv2d(256, 16, kernel_size=3, stride=1, padding=1)
        self.output5_conf = nn.Conv2d(
            256, 4 * self.class_num, kernel_size=3, stride=1, padding=1
        )
        # 3 * 3
        self.block3_1 = ConvBlock(256, 256, kernel_size=1, stride=1, padding=0)
        self.block3_2 = ConvBlock(256, 256, kernel_size=3, stride=1, padding=0)
        self.output3_bbox = nn.Conv2d(256, 16, kernel_size=3, stride=1, padding=1)
        self.output3_conf = nn.Conv2d(
            256, 4 * self.class_num, kernel_size=3, stride=1, padding=1
        )
        # 1 * 1
        self.block1_1 = ConvBlock(256, 256, kernel_size=1, stride=1, padding=0)
        self.block1_2 = ConvBlock(256, 256, kernel_size=3, stride=1, padding=0)
        self.output1_bbox = nn.Conv2d(256, 16, kernel_size=1, stride=1, padding=0)
        self.output1_conf = nn.Conv2d(
            256, 4 * self.class_num, kernel_size=1, stride=1, padding=0
        )

    def forward(self, x):
        # input:
        # x -- images, [batch_size, 3, 320, 320]
        # confidence - [batch_size,4*(10*10+5*5+3*3+1*1),num_of_classes]
        # bboxes - [batch_size,4*(10*10+5*5+3*3+1*1),4]
        bboxes = []
        confidence = []

        x = self.backbone(x)
        # 10*10
        bbox10 = self.output10_bbox(x).flatten(2)
        conf10 = self.output10_conf(x).flatten(2)
        bboxes.append(bbox10)
        confidence.append(conf10)
        # 5*5
        x = self.block5_1(x)
        x = self.block5_2(x)
        bbox5 = self.output5_bbox(x).flatten(2)
        conf5 = self.output5_conf(x).flatten(2)
        bboxes.append(bbox5)
        confidence.append(conf5)
        # 3*3
        x = self.block3_1(x)
        x = self.block3_2(x)
        bbox3 = self.output3_bbox(x).flatten(2)
        conf3 = self.output3_conf(x).flatten(2)
        bboxes.append(bbox3)
        confidence.append(conf3)
        # 1*1
        x = self.block1_1(x)
        x = self.block1_2(x)
        bbox1 = self.output1_bbox(x).flatten(2)
        conf1 = self.output1_conf(x).flatten(2)
        bboxes.append(bbox1)
        confidence.append(conf1)

        # concatenate
        bboxes = torch.cat(bboxes, dim=-1)
        confidence = torch.cat(confidence, dim=-1)
        # permute
        bboxes = bboxes.permute(0, 2, 1)
        confidence = confidence.permute(0, 2, 1)
        # reshape & output
        bboxes = bboxes.reshape(bboxes.size(0), -1, 4)
        confidence = confidence.reshape(confidence.size(0), -1, self.class_num)
        # print(f"confidence shape: {confidence.shape}")  # should be [batch_size, 540, 4]
        # print(f"bboxes shape: {bboxes.shape}")  # should be [batch_size, 540, 4]

        return confidence, bboxes
