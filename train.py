import time
import torch
from utils import visualize_pred
import cv2
from tqdm import tqdm
from torchmetrics import MeanMetric
import numpy as np
from utils import *
import os
import sys
from datetime import timedelta
import torch.nn.functional as F
import matplotlib.pyplot as plt


def train_step(model, dataloader, criterion, optimizer, device="cpu", desc="Train"):
    model.train()
    loss_metric = MeanMetric().to(device)
    pbar = tqdm(dataloader, desc, unit="batch", file=sys.stdout)
    for images, ann_boxes, ann_confs in pbar:
        # move to gpu
        images = images.to(device)
        ann_boxes = ann_boxes.to(device)
        ann_confs = ann_confs.to(device)
        # predict, calc loss, step
        optimizer.zero_grad()
        pred_confs, pred_boxes = model(images)
        loss = criterion(pred_confs, pred_boxes, ann_confs, ann_boxes)
        loss.backward()
        optimizer.step()
        loss_metric.update(loss)
        # update progress bar
        pbar.set_postfix({"batch_loss": f"{loss.item():.4f}"})

    # average loss over batches
    return loss_metric.compute().item()


def train(
    model,
    train_loader,
    val_loader,
    boxs_default,
    criterion,
    optimizer,
    parameters,
    device="cpu",
    save_dir="",
    scheduler=None,
):
    start_time = time.time()
    num_epochs = parameters["epoch_num"]
    # log losses & params
    history = {"loss_train": [], "loss_val": [], "mAp_val": [], "lr": []}
    # track best model
    best_val_loss = float("inf")

    for epoch in range(num_epochs):
        # TRAINING
        avg_loss_train = train_step(model, train_loader, criterion, optimizer, device)
        print(
            "TRAIN[%d] time: %f loss: %f"
            % (epoch, time.time() - start_time, avg_loss_train)
        )

        # VALIDATION
        avg_loss_val, mAp, pr_data = evaluate(
            model,
            val_loader,
            boxs_default,
            criterion,
            device=device,
            save_dir=save_dir,
        )
        print(
            "VAL[%d] time: %f loss: %f mAp: %f"
            % (epoch, time.time() - start_time, avg_loss_val, mAp)
        )
        # Update learning rate
        if scheduler is not None:
            scheduler.step()
        # store history
        history["loss_train"].append(avg_loss_train)
        history["loss_val"].append(avg_loss_val)
        history["mAp_val"].append(mAp)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        # save best model
        if avg_loss_val < best_val_loss:
            best_val_loss = avg_loss_val
            save_best_model(
                save_dir,
                model,
                epoch,
                avg_loss_train,
                avg_loss_val,
                mAp,
                pr_data,
                parameters,
            )

        # save checkpoint
        if epoch % 10 == 9:
            save_path = os.path.join(save_dir, "checkpoint.pth")
            torch.save(model.state_dict(), save_path)
    # get training time
    total_time = time.time() - start_time
    time_str = str(timedelta(seconds=int(total_time)))
    # save history metric plot
    save_train_result(save_dir, history, time_str)


def evaluate(
    model,
    dataloader,
    boxs_default,
    criterion,
    device="cpu",
    save_dir="",
):
    model.eval()
    loss_metric = MeanMetric().to(device)
    all_pred_boxes = []
    all_pred_confs = []
    all_ann_boxes = []
    all_ann_confs = []
    pr_save_path = os.path.join(save_dir, f"val-plot-PR.png")
    with torch.no_grad():
        for images, ann_boxes, ann_confs in dataloader:
            # move to gpu
            images = images.to(device)
            ann_boxes = ann_boxes.to(device)
            ann_confs = ann_confs.to(device)

            pred_confs, pred_boxes = model(images)
            # loss metric
            loss = criterion(pred_confs, pred_boxes, ann_confs, ann_boxes)
            loss_metric.update(loss)
            # get p of [0, 1]
            pred_confs = F.softmax(pred_confs, dim=-1)
            # record map metric
            _pred_confs = pred_confs.detach().cpu().numpy()
            _pred_boxes = pred_boxes.detach().cpu().numpy()
            _ann_confs = ann_confs.detach().cpu().numpy()
            _ann_boxes = ann_boxes.detach().cpu().numpy()
            all_pred_boxes.append(_pred_boxes)
            all_pred_confs.append(_pred_confs)
            all_ann_boxes.append(_ann_boxes)
            all_ann_confs.append(_ann_confs)

        avg_loss = loss_metric.compute().item()
        # calculate mAP and save PR plot
        all_pred_boxes = np.concatenate(all_pred_boxes, axis=0)
        all_pred_confs = np.concatenate(all_pred_confs, axis=0)
        all_ann_boxes = np.concatenate(all_ann_boxes, axis=0)
        all_ann_confs = np.concatenate(all_ann_confs, axis=0)
        mAp, pr_data = generate_mAP(
            all_pred_confs,
            all_pred_boxes,
            all_ann_confs,
            all_ann_boxes,
            boxs_default,
        )
        mAp_value = mAp
        generate_pr_curves(pr_data, mAp, save_path=pr_save_path)
        # optional: compute F1
        # F1score = 2*precision*recall/np.maximum(precision+recall,1e-8)
        # print(F1score)
        return avg_loss, mAp_value, pr_data


def test(
    model,
    dataloader,
    boxs_default,
    device="cpu",
    model_dir="",
    save_dir_name="predict",
    threshold=0.5,
):
    # directly infer on test data, save predictions
    # load model
    model_path = os.path.join(model_dir, "best_model.pt")
    load_model(model, model_path)
    save_pred_path = os.path.join(model_dir, save_dir_name)
    os.makedirs(save_pred_path, exist_ok=True)
    save_txt_path = os.path.join(save_pred_path, "0_predictions_after_nms.txt")

    model.eval()
    pbar = tqdm(dataloader, "Test", unit="batch", file=sys.stdout)
    for i, (images, ann_boxes, ann_confs) in enumerate(pbar):
        # move to gpu
        images = images.to(device)
        ann_boxes = ann_boxes.to(device)
        ann_confs = ann_confs.to(device)

        pred_confs, pred_boxes = model(images)
        pred_confs = F.softmax(pred_confs, dim=-1)

        pred_confs_ = pred_confs[0].detach().cpu().numpy()
        pred_boxes_ = pred_boxes[0].detach().cpu().numpy()
        # apply nms to save final result
        pred_confs_, pred_boxes_ = non_maximum_suppression(
            pred_confs_, pred_boxes_, boxs_default, threshold=threshold
        )
        # save visualization for first image each batch
        img_idx = f"batch_{i}"
        save_img_path = os.path.join(save_pred_path, f"{img_idx}.png")
        visualize_pred(
            pred_confs_,
            pred_boxes_,
            ann_confs[0].detach().cpu().numpy(),
            ann_boxes[0].detach().cpu().numpy(),
            images[0].detach().cpu().numpy(),
            boxs_default,
            save_path=save_img_path,
            threshold=threshold,
        )
        # save this prediction
        save_predictions_to_txt(
            pred_confs_,
            pred_boxes_,
            boxs_default,
            img_name=img_idx,
            save_path=save_txt_path,
        )


def evaluate_map(model, dataloader, boxs_default, device="cpu", model_dir="", nms=True):
    model_path = os.path.join(model_dir, "best_model.pt")
    load_model(model, model_path)
    plot_name = "best-plot-pr.png" if nms else "best_plot_pr.png"

    model.eval()
    all_pred_boxes = []
    all_pred_confs = []
    all_ann_boxes = []
    all_ann_confs = []
    pr_save_path = os.path.join(model_dir, plot_name)
    with torch.no_grad():
        for images, ann_boxes, ann_confs in dataloader:
            # move to gpu
            images = images.to(device)
            ann_boxes = ann_boxes.to(device)
            ann_confs = ann_confs.to(device)

            pred_confs, pred_boxes = model(images)

            # get p of [0, 1]
            pred_confs = F.softmax(pred_confs, dim=-1)

            # record map metric
            _pred_confs = pred_confs.detach().cpu().numpy()
            _pred_boxes = pred_boxes.detach().cpu().numpy()
            if nms:
                # apply nms
                batch_size = pred_confs.shape[0]
                nms_pred_confs = []
                nms_pred_boxes = []
                for i in range(batch_size):
                    img_conf = _pred_confs[i]
                    img_box = _pred_boxes[i]
                    nms_conf, nms_box = non_maximum_suppression(
                        img_conf, img_box, boxs_default, overlap=0.2, threshold=0.6
                    )
                    nms_pred_confs.append(nms_conf)
                    nms_pred_boxes.append(nms_box)
                _pred_confs = np.stack(nms_pred_confs, axis=0)
                _pred_boxes = np.stack(nms_pred_boxes, axis=0)

            _ann_confs = ann_confs.detach().cpu().numpy()
            _ann_boxes = ann_boxes.detach().cpu().numpy()
            all_pred_boxes.append(_pred_boxes)
            all_pred_confs.append(_pred_confs)
            all_ann_boxes.append(_ann_boxes)
            all_ann_confs.append(_ann_confs)

        # calculate mAP and save PR plot
        all_pred_boxes = np.concatenate(all_pred_boxes, axis=0)
        all_pred_confs = np.concatenate(all_pred_confs, axis=0)
        all_ann_boxes = np.concatenate(all_ann_boxes, axis=0)
        all_ann_confs = np.concatenate(all_ann_confs, axis=0)
        mAp, pr_data = generate_mAP(
            all_pred_confs,
            all_pred_boxes,
            all_ann_confs,
            all_ann_boxes,
            boxs_default,
        )
        generate_pr_curves(pr_data, mAp, save_path=pr_save_path)
