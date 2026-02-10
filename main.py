import argparse
import os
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

from dataset import *
from model import *
from utils import *
from train import *

# ---------------------------------- parser ---------------------------------- #
parser = argparse.ArgumentParser()

subparsers = parser.add_subparsers(dest="mode")

# --- test mode ---
test_parser = subparsers.add_parser("test")
test_parser.add_argument(
    "--id", type=str, required=True, help="Model ID (timestamp) to load for testing"
)
test_parser.add_argument(
    "--th", type=float, default=0.5, help="Threshold of output"
)
test_parser.add_argument(
    "--data",
    type=str,
    default="data/test/images/",
    help="Path to test images directory",
)
test_parser.add_argument(
    "--save", type=str, default="predict", help="Directory name to save predictions"
)

# --- train mode ---
train_parser = subparsers.add_parser("train")

# --- evaluation mode ---
eval_parser = subparsers.add_parser("eval")
eval_parser.add_argument(
    "--id", type=str, required=True, help="Model ID (timestamp) to load for evaluation"
)

args = parser.parse_args()

# please google how to use argparse
# a short intro:
# to train: python main.py train
# to test:  python main.py test --id 20251117_020302
# to infer in custom data: python main.py test --id 20251117_020302 --data path-to-custom-data

plt.close()
# -------------------------------- parameters -------------------------------- #
class_num = 4  # cat dog person background
PARAMETERS = {
    "lr": 5e-4,
    "weight_decay": 1e-4,
    "epoch_num": 100,
    "batch_size": 32,
    "optimizer": "SGD",
    "scheduler": "MultiStepLR",
    "criterion": "ce",
    "threshold": 0.5,
    "use_Albumentations": True,
    "loss": "SSD"
}

# set_seed(PARAMETERS["seed"])

# use GPU for training
gpu = True
num_workers = 4
# root directory of project
root_dir = os.getcwd()
SAVE_DIR_ROOT = os.path.join(root_dir, "results")

boxs_default = default_box_generator(
    [10, 5, 3, 1], [0.2, 0.4, 0.6, 0.8], [0.1, 0.3, 0.5, 0.7]
)

# ----------------------------------- model ---------------------------------- #
device = get_device(gpu)
# Create network
network = SSD(class_num)
network.to(device)
cudnn.benchmark = True

# ----------------------------------- train ---------------------------------- #
if args.mode == "train":
    # dataloader
    dataset = COCO(
        "data/train/images/",
        "data/train/annotations/",
        class_num,
        boxs_default,
        mode="train",
        image_size=320,
        threshold=PARAMETERS["threshold"],
        use_Albumentations=PARAMETERS["use_Albumentations"],
    )
    dataset_test = COCO(
        "data/train/images/",
        "data/train/annotations/",
        class_num,
        boxs_default,
        mode="val",
        image_size=320,
        threshold=PARAMETERS["threshold"],
        use_Albumentations=PARAMETERS["use_Albumentations"],
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=PARAMETERS["batch_size"],
        shuffle=True,
        num_workers=num_workers,
    )
    dataloader_test = torch.utils.data.DataLoader(
        dataset_test,
        batch_size=PARAMETERS["batch_size"],
        shuffle=True,
        num_workers=num_workers,
    )
    # visualize_batch(dataloader, boxs_default, num_images=10)
    # optimizer & scheduler
    optimizer_factory = {
        "Adam": lambda: optim.Adam(
            network.parameters(),
            lr=PARAMETERS["lr"],
            weight_decay=PARAMETERS["weight_decay"],
        ),
        "SGD": lambda: optim.SGD(
            network.parameters(),
            lr=PARAMETERS["lr"],
            momentum=0.9,
            weight_decay=PARAMETERS["weight_decay"],
        ),
    }
    scheduler_factory = {
        "ReduceLROnPlateau": lambda: optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-6
        ),
        "MultiStepLR": lambda: torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[80, 100], gamma=0.1
        ),
        "CosineAnnealingLR": lambda: torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=PARAMETERS['epoch_num'], eta_min=1e-6
        ),
    }
    loss_factory = {
        'SSD': SSD_loss,
    }

    optimizer = optimizer_factory[PARAMETERS["optimizer"]]()
    scheduler = scheduler_factory[PARAMETERS["scheduler"]]()
    criterion = loss_factory[PARAMETERS['loss']]
    save_dir = get_save_dir(SAVE_DIR_ROOT)

    train(
        network,
        dataloader,
        dataloader_test,
        boxs_default,
        criterion=criterion,
        optimizer=optimizer,
        parameters=PARAMETERS,
        scheduler=scheduler,
        device=device,
        save_dir=save_dir,
    )
    print(
        "# ----------------------------------- TRAIN DONE ----------------------------------- #"
    )
    print(f"save to {save_dir}")
# ----------------------------------- test ----------------------------------- #
elif args.mode == "test":
    # TEST
    dataset_test = COCO(
        args.data,
        "",
        class_num,
        boxs_default,
        mode="test",
        image_size=320,
    )
    dataloader_test = torch.utils.data.DataLoader(
        dataset_test, batch_size=1, shuffle=False, num_workers=num_workers
    )
    model_dir = os.path.join(SAVE_DIR_ROOT, args.id)
    test(
        network,
        dataloader_test,
        boxs_default,
        model_dir=model_dir,
        device=device,
        save_dir_name=args.save,
        threshold=args.th,
    )
elif args.mode == "eval":
    # regenerate PR plot
    dataset_test = COCO(
        "data/train/images/",
        "data/train/annotations/",
        class_num,
        boxs_default,
        mode="val",
        image_size=320,
        threshold=PARAMETERS["threshold"],
        use_Albumentations=PARAMETERS["use_Albumentations"],
    )
    dataloader_test = torch.utils.data.DataLoader(
        dataset_test,
        batch_size=PARAMETERS["batch_size"],
        shuffle=True,
        num_workers=num_workers,
    )
    model_dir = os.path.join(SAVE_DIR_ROOT, args.id)
    evaluate_map(
        network,
        dataloader_test,
        boxs_default,
        device=device,
        model_dir=model_dir,
        nms=True,
    )
