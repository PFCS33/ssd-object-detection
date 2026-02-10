import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.utils.data
import torchvision.datasets as dset
import torchvision.transforms as T
import torchvision.utils as vutils
from torch.autograd import Variable
import torch.nn.functional as F
import numpy as np
import os
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2


# generate default bounding boxes
def default_box_generator(layers, large_scale, small_scale):
    # input:
    # layers      -- a list of sizes of the output layers. in this assignment, it is set to [10,5,3,1].
    # large_scale -- a list of sizes for the larger bounding boxes. in this assignment, it is set to [0.2,0.4,0.6,0.8].
    # small_scale -- a list of sizes for the smaller bounding boxes. in this assignment, it is set to [0.1,0.3,0.5,0.7].

    # output:
    # boxes -- default bounding boxes, shape=[box_num,8]. box_num=4*(10*10+5*5+3*3+1*1) for this assignment.

    # create an numpy array "boxes" to store default bounding boxes
    # you can create an array with shape [10*10+5*5+3*3+1*1,4,8], and later reshape it to [box_num,8]
    # the first dimension means number of cells, 10*10+5*5+3*3+1*1
    # the second dimension 4 means each cell has 4 default bounding boxes.
    # their sizes are [ssize,ssize], [lsize,lsize], [lsize*sqrt(2),lsize/sqrt(2)], [lsize/sqrt(2),lsize*sqrt(2)],
    # where ssize is the corresponding size in "small_scale" and lsize is the corresponding size in "large_scale".
    # for a cell in layer[i], you should use ssize=small_scale[i] and lsize=large_scale[i].
    # the last dimension 8 means each default bounding box has 8 attributes: [x_center, y_center, box_width, box_height, x_min, y_min, x_max, y_max]
    BOX_PER_CELL = 4
    ATTR_PER_BOX = 8
    total_cells = sum(l**2 for l in layers)
    boxes = np.zeros((total_cells, BOX_PER_CELL, ATTR_PER_BOX), dtype=np.float32)
    cell_idx = 0
    # iterate over each scale of grids
    for layer_idx, layer in enumerate(layers):
        lsize = large_scale[layer_idx]
        ssize = small_scale[layer_idx]
        # iterate over each cell
        for row in range(layer):
            for col in range(layer):
                center_x = (col + 0.5) / layer  # use column position for x
                center_y = (row + 0.5) / layer  # use row position for y
                for box_idx in range(0, BOX_PER_CELL):
                    # generate 8 coords per box
                    if box_idx == 0:
                        width = ssize
                        height = ssize
                    elif box_idx == 1:
                        width = lsize
                        height = lsize
                    elif box_idx == 2:
                        width = lsize * np.sqrt(2)
                        height = lsize / np.sqrt(2)
                    else:
                        width = lsize / np.sqrt(2)
                        height = lsize * np.sqrt(2)
                        pass
                    # clip
                    x_min = max(center_x - width / 2, 0)
                    y_min = max(center_y - height / 2, 0)
                    x_max = min(center_x + width / 2, 1)
                    y_max = min(center_y + height / 2, 1)
                    # add coords to array
                    boxes[cell_idx, box_idx] = [
                        center_x,
                        center_y,
                        width,
                        height,
                        x_min,
                        y_min,
                        x_max,
                        y_max,
                    ]
                cell_idx += 1

    return boxes.reshape(-1, ATTR_PER_BOX)


# this is an example implementation of IOU.
# It is different from the one used in YOLO, please pay attention.
# you can define your own iou function if you are not used to the inputs of this one.
def iou(boxs_default, x_min, y_min, x_max, y_max):
    # input:
    # boxes -- [num_of_boxes, 4], a list of boxes stored as [box_1,box_2, ...], where box_1 = [x1_min, y1_min, x1_max, y1_max].
    # x_min,y_min,x_max,y_max -- another box (box_r)

    # output:
    # ious between the "boxes" and the "another box": [iou(box_1,box_r), iou(box_2,box_r), ...], shape = [num_of_boxes]

    inter = np.maximum(
        np.minimum(boxs_default[:, 2], x_max) - np.maximum(boxs_default[:, 0], x_min), 0
    ) * np.maximum(
        np.minimum(boxs_default[:, 3], y_max) - np.maximum(boxs_default[:, 1], y_min), 0
    )
    area_a = (boxs_default[:, 2] - boxs_default[:, 0]) * (
        boxs_default[:, 3] - boxs_default[:, 1]
    )
    area_b = (x_max - x_min) * (y_max - y_min)
    union = area_a + area_b - inter
    return inter / np.maximum(union, 1e-8)


def match(
    ann_box, ann_confidence, boxs_default, threshold, cat_id, x_min, y_min, x_max, y_max
):
    # input:
    # ann_box                 -- [num_of_boxes,4], ground truth bounding boxes to be updated
    # ann_confidence          -- [num_of_boxes,number_of_classes], ground truth class labels to be updated
    # boxs_default            -- [num_of_boxes,8], default bounding boxes
    # threshold               -- if a default bounding box and the ground truth bounding box have iou>threshold, then this default bounding box will be used as an anchor
    # cat_id                  -- class id, 0-cat, 1-dog, 2-person
    # x_min,y_min,x_max,y_max -- bounding box

    # compute iou
    ious = iou(boxs_default[:, 4:8], x_min, y_min, x_max, y_max)

    ious_true = ious > threshold
    # update ann_box and ann_confidence, with respect to the ious and the default bounding boxes.
    matching_indices = np.where(ious_true)[0]
    if len(matching_indices) > 0:
        # update ann_confidence
        ann_confidence[matching_indices, :] = 0
        ann_confidence[matching_indices, cat_id] = 1
        # update ann_box
        gx = (x_min + x_max) / 2.0
        gy = (y_min + y_max) / 2.0
        gw = x_max - x_min
        gh = y_max - y_min
        all_px, all_py, all_pw, all_ph = boxs_default[matching_indices, :4].T
        all_tx = (gx - all_px) / all_pw
        all_ty = (gy - all_py) / all_ph
        all_tw = np.log(gw / all_pw)
        all_th = np.log(gh / all_ph)
        ann_box[matching_indices] = np.stack([all_tx, all_ty, all_tw, all_th], axis=-1)
    else:
        best_idx = np.argmax(ious)
        # make sure at least one default bounding box is used
        ann_confidence[best_idx, :] = 0
        ann_confidence[best_idx, cat_id] = 1
        # update ann_box
        px, py, pw, ph = boxs_default[best_idx, :4]
        gx = (x_min + x_max) / 2.0
        gy = (y_min + y_max) / 2.0
        gw = x_max - x_min
        gh = y_max - y_min
        tx = (gx - px) / pw
        ty = (gy - py) / ph
        tw = np.log(gw / pw)
        th = np.log(gh / ph)
        ann_box[best_idx] = [tx, ty, tw, th]


def match_all(ann_box, ann_confidence, boxs_default, threshold, gt_boxes):
    # Match all GT boxes to default boxes at once, pick largest iou if multiple gt match one default box

    # Input:
    # - ann_box: [num_default, 4]
    # - ann_confidence: [num_default, num_classes]
    # - boxs_default: [num_default, 8]
    # - threshold: IoU threshold (0.5)
    # - gt_boxes: list of [class_id, x_min, y_min, x_max, y_max]
    ious = np.array(
        [iou(boxs_default[:, 4:8], gt[1], gt[2], gt[3], gt[4]) for gt in gt_boxes]
    ).T  # [num_default, num_gt]
    max_ious = np.max(ious, axis=1)
    max_ious_gt_indices = np.argmax(ious, axis=1)

    # step1. assign valid gt to default
    matching_default_indices = np.where(max_ious > threshold)[0]
    matching_gt_indices = max_ious_gt_indices[matching_default_indices]
    selected_gts = np.array(gt_boxes)[matching_gt_indices]
    cat_ids = selected_gts[:, 0].astype(int)
    x_mins = selected_gts[:, 1]
    y_mins = selected_gts[:, 2]
    x_maxs = selected_gts[:, 3]
    y_maxs = selected_gts[:, 4]

    # update ann_confidence
    ann_confidence[matching_default_indices, :] = 0
    ann_confidence[matching_default_indices, cat_ids] = 1
    # update ann_box
    pxs, pys, pws, phs = boxs_default[matching_default_indices, :4].T
    gxs = (x_mins + x_maxs) / 2.0
    gys = (y_mins + y_maxs) / 2.0
    gws = x_maxs - x_mins
    ghs = y_maxs - y_mins
    txs = (gxs - pxs) / pws
    tys = (gys - pys) / phs
    tws = np.log(gws / pws)
    ths = np.log(ghs / phs)
    ann_box[matching_default_indices] = np.stack([txs, tys, tws, ths], axis=-1)

    # step2. ensure gt has at least one assignment
    for gt_idx in range(len(gt_boxes)):
        if gt_idx not in matching_gt_indices:
            gt_box = gt_boxes[gt_idx]
            cat_id = int(gt_box[0])
            x_min, y_min, x_max, y_max = gt_box[1], gt_box[2], gt_box[3], gt_box[4]
            best_default_idx = np.argmax(ious[:, gt_idx])
            # update ann_confidence
            ann_confidence[best_default_idx, :] = 0
            ann_confidence[best_default_idx, cat_id] = 1
            # update ann_box
            px, py, pw, ph = boxs_default[best_default_idx, :4]
            gx = (x_min + x_max) / 2.0
            gy = (y_min + y_max) / 2.0
            gw = x_max - x_min
            gh = y_max - y_min
            tx = (gx - px) / pw
            ty = (gy - py) / ph
            tw = np.log(gw / pw)
            th = np.log(gh / ph)
            ann_box[best_default_idx] = [tx, ty, tw, th]


class COCO(torch.utils.data.Dataset):
    def __init__(
        self,
        imgdir,
        anndir,
        class_num,
        boxs_default,
        mode="train",  # ['train','val','test']
        image_size=320,
        threshold=0.5,
        use_Albumentations=False,
    ):
        self.mode = mode
        self.imgdir = imgdir
        self.anndir = anndir
        self.class_num = class_num

        # overlap threshold for deciding whether a bounding box carries an object or no
        self.threshold = threshold
        self.boxs_default = boxs_default
        self.box_num = len(self.boxs_default)

        self.img_names = sorted(os.listdir(self.imgdir))
        self.image_size = image_size

        # transform
        self.use_Albumentations = use_Albumentations
        # albumentations version
        self.albu_train_transform = A.Compose(
            [
                A.RandomResizedCrop(
                    size=(self.image_size, self.image_size),
                    scale=(0.6, 1.0),  
                    ratio=(0.75, 1.33),
                    p=1.0,
                ),
                A.HorizontalFlip(p=0.5),
                A.OneOf(
                    [  # Add more augmentations
                        A.MotionBlur(p=1.0),
                        A.GaussianBlur(p=1.0),
                        A.GaussNoise(p=1.0),
                    ],
                    p=0.3,
                ),
                A.ColorJitter(
                    brightness=0.4, 
                    contrast=0.4,
                    saturation=0.4,
                    hue=0.15,  
                    p=0.7, 
                ),
                A.RandomBrightnessContrast(p=0.3),
            ],
            bbox_params=A.BboxParams(
                format="pascal_voc",
                min_visibility=0.3, 
                min_area=16,
                label_fields=["class_labels"],
            ),
        )
        self.albu_val_transform = A.Compose(
            [
                A.Resize(height=self.image_size, width=self.image_size),
            ],
            bbox_params=A.BboxParams(
                format="pascal_voc", label_fields=["class_labels"]
            ),
        )
        # torch verision
        self.normalize_transform = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.color_transform = T.Compose(
            [
                T.ToPILImage(),
                T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            ]
        )

        # notice:
        # you can split the dataset into 90% training and 10% validation here, by slicing self.img_names with respect to self.train
        if mode != "test":
            split_idx = int(len(self.img_names) * 0.9)
            if mode == "train":
                self.img_names = self.img_names[0:split_idx]
            else:
                self.img_names = self.img_names[split_idx:]

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, index):
        # [1,0,0,0] -> cat
        # [0,1,0,0] -> dog
        # [0,0,1,0] -> person
        # [0,0,0,1] -> background
        # bounding boxes
        ann_box = np.zeros([self.box_num, 4], np.float32)
        # one-hot vectors with four classes
        ann_confidence = np.zeros([self.box_num, self.class_num], np.float32)
        # the default class for all cells is set to "background"
        ann_confidence[:, -1] = 1
        # read image & gt box
        img_path = self.imgdir + self.img_names[index]
        ann_path = self.anndir + self.img_names[index][:-3] + "txt"
        img = cv2.imread(img_path)  # (H, W, C) np array
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        gt_boxes = []
        if self.mode != "test":
            with open(ann_path, "r") as f:
                for line in f:
                    cls_id, x_min, y_min, bw, bh = map(float, line.strip().split())
                    cls_id = int(cls_id)
                    x_max = x_min + bw
                    y_max = y_min + bh
                    gt_boxes.append([cls_id, x_min, y_min, x_max, y_max])

        # augmentation
        img, gt_boxes = self._augment(img, gt_boxes)

        # normolize gt box
        if self.mode != "test":
            height, width = img.shape[:2]
            gt_boxes = [
                [
                    box[0],
                    np.clip(box[1] / width, 0, 1),
                    np.clip(box[2] / height, 0, 1),
                    np.clip(box[3] / width, 0, 1),
                    np.clip(box[4] / height, 0, 1),
                ]
                for box in gt_boxes
            ]
            # generate'label', match gt with default boxes
            if len(gt_boxes) > 0:
                match_all(
                    ann_box, ann_confidence, self.boxs_default, self.threshold, gt_boxes
                )

        # normalize img
        img = self.normalize_transform(img)
        # convert ann to tensors
        ann_box = torch.from_numpy(ann_box).float()
        ann_confidence = torch.from_numpy(ann_confidence).float()

        return img, ann_box, ann_confidence

    def _augment(self, img, gt_boxes):
        # Input:
        # - img: np array (H, W, 3), RGB, [0, 255]
        # - gt_boxes: list of [class_id, x_min, y_min, x_max, y_max]

        if self.use_Albumentations:
            boxes = [[box[1], box[2], box[3], box[4]] for box in gt_boxes]
            class_labels = [int(box[0]) for box in gt_boxes]
            if self.mode == "train":
                transformed = self.albu_train_transform(
                    image=img, bboxes=boxes, class_labels=class_labels
                )
            else:
                transformed = self.albu_val_transform(
                    image=img, bboxes=boxes, class_labels=class_labels
                )

            img = transformed["image"]
            # convert back
            gt_boxes = []
            for bbox, cls_id in zip(transformed["bboxes"], transformed["class_labels"]):
                gt_boxes.append([cls_id, bbox[0], bbox[1], bbox[2], bbox[3]])
        else:
            if self.mode == "train":
                # 1. crop & resize
                img, gt_boxes = self._random_crop(img, gt_boxes)
                img, gt_boxes = self._resize(img, gt_boxes, self.image_size)
                # 2. horizontal flip
                if np.random.rand() < 0.5:
                    img = cv2.flip(img, 1)
                    width = img.shape[1]
                    gt_boxes = [
                        [box[0], width - box[3], box[2], width - box[1], box[4]]
                        for box in gt_boxes
                    ]
                # 3. color jittering
                if np.random.rand() < 0.5:
                    img = np.array(self.color_transform(img))
            else:
                img, gt_boxes = self._resize(img, gt_boxes, self.image_size)
        return img, gt_boxes

    def _random_crop(self, img, gt_boxes, scale=(0.6, 1.0), ratio=(0.75, 1.33)):
        # Input:
        # - img: np array (H, W, 3), RGB, [0, 255]

        target_scale = np.random.uniform(scale[0], scale[1])
        target_ratio = np.random.uniform(ratio[0], ratio[1])
        height, width = img.shape[:2]
        target_area = height * width * target_scale
        # new width & height
        crop_h = min(int(np.sqrt(target_area / target_ratio)), height)
        crop_w = min(int(np.sqrt(target_area * target_ratio)), width)
        # position of left corner
        top = np.random.randint(0, height - crop_h + 1)
        left = np.random.randint(0, width - crop_w + 1)
        # crop image
        img = img[top : top + crop_h, left : left + crop_w]
        # adjust boxes
        cropped_gt_boxes = []
        for box in gt_boxes:
            cls_id, x_min, y_min, x_max, y_max = box
            # coord transformation
            x_min = np.clip(x_min - left, 0, crop_w)
            x_max = np.clip(x_max - left, 0, crop_w)
            y_min = np.clip(y_min - top, 0, crop_h)
            y_max = np.clip(y_max - top, 0, crop_h)
            # keep if still in the cropped img
            if x_max > x_min and y_max > y_min:
                cropped_gt_boxes.append([cls_id, x_min, y_min, x_max, y_max])

        return img, cropped_gt_boxes

    def _resize(
        self,
        img,
        gt_boxes,
        size,
    ):
        height, width = img.shape[:2]
        # resize img
        img = cv2.resize(img, (size, size))
        # resize box
        scale_x = size / width
        scale_y = size / height
        scaled_gt_boxes = [
            [
                box[0],
                box[1] * scale_x,
                box[2] * scale_y,
                box[3] * scale_x,
                box[4] * scale_y,
            ]
            for box in gt_boxes
        ]
        return img, scaled_gt_boxes
