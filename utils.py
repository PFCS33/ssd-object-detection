import numpy as np
import cv2
from dataset import iou
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
import random
import gc
from datetime import datetime
import os

colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
# use [blue green red] to represent different classes


def decode_boxes(pred_box, default_boxes):
    # pred_box: (N, 540, 4) / (540, 4)   tx, ty, tw, th
    # default_boxes: (540, 4)  px, py, pw, ph
    # return: (N, 540, 4) decoded xywh
    px, py, pw, ph = default_boxes.T
    tx, ty, tw, th = (
        pred_box[..., 0],
        pred_box[..., 1],
        pred_box[..., 2],
        pred_box[..., 3],
    )
    gx = px + tx * pw
    gy = py + ty * ph
    gw = pw * np.exp(tw)
    gh = ph * np.exp(th)

    return np.stack([gx, gy, gw, gh], axis=-1)


def xywh_to_xxyy(boxes):
    # boxes: (N, 4)
    x, y, w, h = boxes.T
    return np.stack(
        [
            np.clip(x - w / 2, 0, 1),
            np.clip(y - h / 2, 0, 1),
            np.clip(x + w / 2, 0, 1),
            np.clip(y + h / 2, 0, 1),
        ],
        axis=-1,
    )


def draw_box_on_image(image, coords, color, text=""):
    # coords: xmin, ymin, xmax, ymax
    h, w, _ = image.shape
    x1, y1, x2, y2 = coords
    x1 = int(x1 * w)
    y1 = int(y1 * h)
    x2 = int(x2 * w)
    y2 = int(y2 * h)
    # draw bbox
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    if text:
        # get text size
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        # draw rectangle
        bg_x1 = x1
        bg_y1 = y1 - text_h - baseline - 5
        bg_x2 = x1 + text_w + 4
        bg_y2 = y1
        # if text going above boundary
        if bg_y1 < 0:
            bg_y1 = y1
            bg_y2 = y1 + text_h + baseline + 5
        cv2.rectangle(image, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)   
        # draw white front on background
        text_y = bg_y1 + text_h + 2 if bg_y1 >= 0 else bg_y1 + text_h + 2
        cv2.putText(image, text, (x1 + 2, text_y), font, font_scale, (255, 255, 255), thickness)

def denormalize_image(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    # Input: (C, H, W), [0,1], np array
    # Output: (H, W, C), [0, 255]
    image = np.transpose(image, (1, 2, 0))
    image = image * std + mean
    image = np.clip(image, 0, 1)
    image = (image * 255).astype(np.uint8)
    return image


def visualize_pred(
    pred_confidence,
    pred_box,
    ann_confidence,
    ann_box,
    image_,
    boxs_default,
    save_path=None,
    infer=True,
    threshold=0.5
):
    # visulize & save predictions for one image
    # input:
    # windowname      -- the name of the window to display the images
    # pred_confidence -- the predicted class labels from SSD, [num_of_boxes, num_of_classes]
    # pred_box        -- the predicted bounding boxes from SSD, [num_of_boxes, 4]
    # ann_confidence  -- the ground truth class labels, [num_of_boxes, num_of_classes]
    # ann_box         -- the ground truth bounding boxes, [num_of_boxes, 4]
    # image_          -- the input image to the network
    # boxs_default    -- default bounding boxes, [num_of_boxes, 8]

    color_map = {
        0: (255, 80, 80),  # Red-ish
        1: (80, 200, 120),  # Green-ish
        2: (80, 140, 255),  # Blue-ish
    }
    cls_name_map = {0: "cat", 1: "dog", 2: "person"}
    _, class_num = pred_confidence.shape
    # class_num = 4
    class_num = class_num - 1
    # class_num = 3 now, because we do not need the last class (background)
    # denormalize image
    image = denormalize_image(image_)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    image1 = image.copy()
    image2 = image.copy()
    image3 = image.copy()
    image4 = image.copy()

    # image1: draw ground truth bounding boxes on image1
    # image2: draw ground truth "default" boxes on image2 (to show that you have assigned the object to the correct cell/cells)
    # image3: draw network-predicted bounding boxes on image3
    # image4: draw network-predicted "default" boxes on image4 (to show which cell does your network think that contains an object)

    # box coords convert
    boxs_default_xywh = boxs_default[:, 0:4]  # [num_boxes, 4] - px, py, pw, ph
    pred_boxes_decoded = xywh_to_xxyy(
        decode_boxes(pred_box, boxs_default_xywh)
    )  # [num_boxes, 4]
    ann_boxes_decoded = xywh_to_xxyy(
        decode_boxes(ann_box, boxs_default_xywh)
    )  # [num_boxes, 4]

    # draw ground truth (no need on infer)
    for i in range(len(ann_confidence)):
        for j in range(class_num):
            if (
                ann_confidence[i, j] > threshold
            ):  # if the network/ground_truth has high confidence on cell[i] with class[j]
                color = color_map[j]
                cls_name = cls_name_map[j]
                # image1: draw ground truth bounding boxes on image1
                draw_box_on_image(
                    image1, ann_boxes_decoded[i], color, f"GT[{cls_name}]"
                )
                # image2: draw ground truth "default" boxes on image2 (to show that you have assigned the object to the correct cell/cells)
                draw_box_on_image(
                    image2, boxs_default[i, 4:8], color, f"GT_default[{cls_name}]"
                )

    # pred
    for i in range(len(pred_confidence)):
        for j in range(class_num):
            if pred_confidence[i, j] > threshold:
                color = color_map[j]
                cls_name = cls_name_map[j]
                # image3: draw network-predicted bounding boxes on image3
                draw_box_on_image(
                    image3,
                    pred_boxes_decoded[i],
                    color,
                    f"Predict[{cls_name}]:{pred_confidence[i, j]:.4f}",
                )
                # image4: draw network-predicted "default" boxes on image4 (to show which cell does your network think that contains an object)
                draw_box_on_image(
                    image4,
                    boxs_default[i, 4:8],
                    color,
                    f"Predict_default[{cls_name}]:{pred_confidence[i, j]:.4f}",
                )

    # combine four images into one
    if infer is False: 
        h, w, _ = image1.shape
        image = np.zeros([h * 2, w * 2, 3], np.uint8)
        image[:h, :w] = image1
        image[:h, w:] = image2
        image[h:, :w] = image3
        image[h:, w:] = image4
    else:
        image = image3
    # cv2.imshow(windowname + " [[gt_box,gt_dft],[pd_box,pd_dft]]", image)
    if save_path is not None:
        cv2.imwrite(save_path, image) 
    # if you are using a server, you may not be able to display the image.
    # in that case, please save the image using cv2.imwrite and check the saved image for visualization.


def non_maximum_suppression(
    confidence_, box_, boxs_default, overlap=0.2, threshold=0.5
):
    # non maximum suppression for one image prediction
    # input:
    # confidence_  -- np array, the predicted class labels from SSD, [num_of_boxes, num_of_classes]
    # box_         -- np array, the predicted bounding boxes from SSD, [num_of_boxes, 4]
    # boxs_default -- default bounding boxes, [num_of_boxes, 8]
    # overlap      -- if two bounding boxes in the same class have iou > overlap, then one of the boxes must be suppressed
    # threshold    -- if one class in one cell has confidence > threshold, then consider this cell carrying a bounding box with this class.

    # output:
    # (540, 4), supressed with conf = 0

    box_num = confidence_.shape[0]
    class_num = confidence_.shape[-1]
    # suppressed version
    confidence = confidence_.copy()
    box = box_.copy()
    # convert relative coords to absolute corner coords using box default
    box_decode = decode_boxes(box_, boxs_default[:, 0:4])
    box_corner = xywh_to_xxyy(box_decode)
    x_mins, y_mins, x_maxs, y_maxs = box_corner.T

    for cls_id in range(0, class_num - 1):  # exclude background
        box_indices_per_cls = np.where(confidence[:, cls_id] > threshold)[0]
        while len(box_indices_per_cls) > 0:
            conf_scores = confidence[box_indices_per_cls, cls_id]
            best_box_idx = box_indices_per_cls[np.argmax(conf_scores)]
            ious = iou(
                box_corner[box_indices_per_cls],
                x_mins[best_box_idx],
                y_mins[best_box_idx],
                x_maxs[best_box_idx],
                y_maxs[best_box_idx],
            )
            remove_indices = box_indices_per_cls[ious > overlap]
            suppress_indices = remove_indices[
                remove_indices != best_box_idx
            ]  # exclude best_box itself
            # set 0 in confidence, supress
            confidence[suppress_indices, cls_id] = 0
            box_indices_per_cls = box_indices_per_cls[
                ~np.isin(box_indices_per_cls, remove_indices)
            ]
    return confidence, box


def generate_mAP(
    pred_confidence, pred_box, ann_confidence, ann_box, boxs_default, 
    interpolate_mode="11p" # 11p or a11-point interpolation
):
    # generate mAP@50
    # Input:
    #   pred_confidence: [N, 540, 4]
    # Returns:
    #   mAP: float
    #   pr_data: dict {cls_id: (recalls, precisions, ap)}
    threshold = 0.5  # IoU threshold for mAP@50
    conf_threshold = 0.001  # lower confidence threshold
    num_classes = ann_confidence.shape[-1]

    # decode boxes
    boxs_default_xywh = boxs_default[:, 0:4]
    pred_boxes = decode_boxes(pred_box, boxs_default_xywh)
    ann_box = decode_boxes(ann_box, boxs_default_xywh)

    # assign each box to one class
    pred_cls = np.argmax(pred_confidence, axis=-1)
    pred_scores = np.max(pred_confidence, axis=-1)

    APs = []
    pr_data = {}

    for cls_id in range(num_classes - 1):  # skip background
        # track which image each prediction/GT comes from
        all_pred_boxes = []
        all_pred_confs = []
        all_pred_img_ids = []
        all_gt_boxes = []
        all_gt_img_ids = []
        for img_id in range(len(pred_boxes)):
            # get predictions for this image and class
            img_mask = (pred_cls[img_id] == cls_id) & (
                pred_scores[img_id] > conf_threshold
            )
            img_pred_boxes = pred_boxes[img_id][img_mask]
            img_pred_confs = pred_scores[img_id][img_mask]

            all_pred_boxes.extend(img_pred_boxes)
            all_pred_confs.extend(img_pred_confs)
            all_pred_img_ids.extend([img_id] * len(img_pred_boxes))

            # get GT boxes for this image and class
            img_gt_mask = ann_confidence[img_id, :, cls_id] == 1
            img_gt_boxes = ann_box[img_id][img_gt_mask]

            all_gt_boxes.extend(img_gt_boxes)
            all_gt_img_ids.extend([img_id] * len(img_gt_boxes))

        if len(all_gt_boxes) == 0:
            continue
        if len(all_pred_boxes) == 0:
            APs.append(0)
            pr_data[cls_id] = (np.array([0.0]), np.array([0.0]), 0.0)
            continue

        # sort all predictions by confidence
        all_pred_boxes = np.array(all_pred_boxes)
        all_pred_confs = np.array(all_pred_confs)
        all_pred_img_ids = np.array(all_pred_img_ids)
        all_gt_boxes = np.array(all_gt_boxes)
        all_gt_img_ids = np.array(all_gt_img_ids)

        idx_order = np.argsort(-all_pred_confs)
        all_pred_boxes = all_pred_boxes[idx_order]
        all_pred_confs = all_pred_confs[idx_order]
        all_pred_img_ids = all_pred_img_ids[idx_order]

        # convert box to xyxy format
        all_pred_boxes = xywh_to_xxyy(all_pred_boxes)
        all_gt_boxes = xywh_to_xxyy(all_gt_boxes)

        # track matched GT match status per image
        matched_gt_flags = {
            img_id: np.zeros(np.sum(all_gt_img_ids == img_id), dtype=bool)
            for img_id in np.unique(all_gt_img_ids)
        }

        TPs = np.zeros(len(all_pred_boxes))
        FPs = np.zeros(len(all_pred_boxes))

        for i, (pred_box, pred_img_id) in enumerate(
            zip(all_pred_boxes, all_pred_img_ids)
        ):
            # only match with GT from same image
            same_img_mask = all_gt_img_ids == pred_img_id
            img_gt_boxes = all_gt_boxes[same_img_mask]

            if len(img_gt_boxes) == 0:
                FPs[i] = 1
                continue

            # compute IoU
            ious = iou(img_gt_boxes, pred_box[0], pred_box[1], pred_box[2], pred_box[3])
            best_gt_idx = np.argmax(ious)
            best_iou = ious[best_gt_idx]

            if best_iou >= threshold and not matched_gt_flags[pred_img_id][best_gt_idx]:
                TPs[i] = 1
                matched_gt_flags[pred_img_id][best_gt_idx] = True
            else:
                FPs[i] = 1

        # calculate precision and recall
        tp = np.cumsum(TPs)
        fp = np.cumsum(FPs)
        recalls = tp / len(all_gt_boxes)
        precisions = tp / (tp + fp + 1e-8)

        # 11-point interpolation
        if interpolate_mode=='11p': 
            ap = 0
            for t in np.linspace(0, 1, 11):
                current_precisions = precisions[recalls >= t]
                ap += current_precisions.max() if current_precisions.size else 0
            ap /= 11
        else: 
        # all interpolation
            precisions_interp = np.maximum.accumulate(precisions[::-1])[::-1]
            # add boundary points: (0, 0) at start and (1, 0) at end
            recalls_all = np.concatenate([[0], recalls, [1]])
            precisions_all = np.concatenate([[0], precisions_interp, [0]])
            # compute area under the curve using sum of rectangles
            ap = np.sum((recalls_all[1:] - recalls_all[:-1]) * precisions_all[1:])

        APs.append(ap)
        pr_data[cls_id] = (recalls, precisions, ap)

    return np.mean(APs), pr_data


def generate_pr_curves(
    data,
    mAP,
    threshold="50",
    class_names={0: "cat", 1: "dog", 2: "person"},
    save_path=None,
):
    # Input:
    #   data: dict {cls_id: (recalls, precisions, ap)}
    # Rereutn:
    #   fig

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = {
        0: (80 / 255, 80 / 255, 255 / 255),  # red-ish
        1: (120 / 255, 200 / 255, 80 / 255),  # green-ish
        2: (255 / 255, 140 / 255, 80 / 255),  # blue-ish
    }
    all_recalls = []
    for cls_id, (recalls, precisions, ap) in data.items():
        # set class name
        if class_names:
            label = f"{class_names[cls_id]} (AP={ap:.3f})"
        else:
            label = f"Class {cls_id} (AP={ap:.3f})"

        # plot curve
        ax.plot(
            recalls,
            precisions,
            color=colors[cls_id],
            linewidth=2.5,
            label=label,
            marker="o" if len(recalls) < 20 else None,
            markersize=4,
            alpha=0.8,
        )
        all_recalls.extend(recalls)

    ax.set_xlabel("Recall", fontsize=13, fontweight="bold")
    ax.set_ylabel("Precision", fontsize=13, fontweight="bold")
    ax.set_title(
        f"Precision-Recall Curves\nmAP@{threshold} = {mAP:.4f}",
        fontsize=15,
        fontweight="bold",
        pad=20,
    )
    min_recall = max(0, min(all_recalls) - 0.05)
    max_recall = min(1, max(all_recalls) + 0.05)
    ax.set_xlim([min_recall, max_recall])
    ax.set_ylim([-0.02, 1.05])
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.8)
    ax.legend(loc="best", fontsize=11, framealpha=0.9)
    ax.tick_params(labelsize=11)

    # reference lines
    ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5, linewidth=1)
    ax.axvline(x=0.5, color="gray", linestyle=":", alpha=0.5, linewidth=1)

    plt.tight_layout()

    # save if path provided
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def visualize_batch(dataloader, boxs_default, num_images=8):
    # check first num_images of images in dataloader
    images, ann_boxes, ann_confidences = next(iter(dataloader))
    num_images = min(num_images, images.size(0))

    # anti-normalize
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    # create plots
    cols = 4
    rows = (num_images + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    axes = axes.flatten() if num_images > 1 else [axes]

    class_names = ["cat", "dog", "person", "background"]
    colors = ["red", "blue", "green", "gray"]

    for idx in range(num_images):
        img = images[idx] * std + mean
        img = torch.clamp(img, 0, 1)
        img = img.permute(1, 2, 0).cpu().numpy()

        axes[idx].imshow(img)
        axes[idx].axis("off")

        ann_box = ann_boxes[idx]  # [box_num, 4]
        ann_conf = ann_confidences[idx]  # [box_num, class_num]

        class_ids = torch.argmax(ann_conf, dim=1)  # [box_num]
        valid_mask = class_ids != (len(class_names) - 1)  # non-background bbox

        valid_count = 0
        for i in range(len(boxs_default)):
            if valid_mask[i]:
                # decode gt box coordinates
                default_box = boxs_default[i]  # [x_center, y_center, w, h]
                offset = ann_box[i]  # [dx, dy, dw, dh]

                pred_x = offset[0] * default_box[2] + default_box[0]
                pred_y = offset[1] * default_box[3] + default_box[1]
                pred_w = torch.exp(offset[2]) * default_box[2]
                pred_h = torch.exp(offset[3]) * default_box[3]

                x_min = (pred_x - pred_w / 2) * 320
                y_min = (pred_y - pred_h / 2) * 320
                x_max = (pred_x + pred_w / 2) * 320
                y_max = (pred_y + pred_h / 2) * 320

                width = x_max - x_min
                height = y_max - y_min
                if width > 1 and height > 1:
                    cls_id = class_ids[i].item()

                    rect = patches.Rectangle(
                        (x_min, y_min),
                        width,
                        height,
                        linewidth=2,
                        edgecolor=colors[cls_id],
                        facecolor="none",
                    )
                    axes[idx].add_patch(rect)

                    axes[idx].text(
                        x_min,
                        y_min - 2,
                        class_names[cls_id],
                        color="white",
                        fontsize=8,
                        weight="bold",
                        bbox=dict(facecolor=colors[cls_id], alpha=0.7, pad=1),
                    )
                    valid_count += 1

        axes[idx].set_title(f"Sample {idx} ({valid_count} boxes)", fontsize=10)

    # hide extra plots
    for idx in range(num_images, len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    plt.savefig("test/view-batch.png")


def set_seed(seed=42):
    # Python random
    random.seed(seed)
    # Numpy
    np.random.seed(seed)
    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # CUDA
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # OpenCV
    cv2.setRNGSeed(seed)


def get_device(gpu):
    # return device based on gpu availability and user preference
    if gpu and torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.cuda.empty_cache()
        gc.collect()
    elif gpu and torch.backends.mps.is_available():
        device = torch.device("mps")
        # clear cache
        torch.mps.empty_cache()
    else:
        device = torch.device("cpu")
    return device


def get_save_dir(root):
    # crate result dir for each training
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_path = os.path.join(root, timestamp)
    os.makedirs(dir_path, exist_ok=True)
    return dir_path


def save_best_model(
    save_dir, model, epoch, train_loss, val_loss, mAp, pr_data, parameters={}
):
    # save info of best model during training
    # save model
    model_path = os.path.join(save_dir, "best_model.pt")
    torch.save(model.state_dict(), model_path)
    # save params
    params_path = os.path.join(save_dir, "best_params.txt")
    with open(params_path, "w") as f:
        f.write(f"save at epochs: {epoch}\n")
        f.write(f"loss_train: {train_loss}\n")
        f.write(f"loss_val: {val_loss}\n")
        f.write(f"mAp: {mAp}\n")

        for key, value in parameters.items():
            f.write(f"{key}: {value}\n")
    # save pr plot
    pr_path = os.path.join(save_dir, "best_plot_pr.png")
    generate_pr_curves(pr_data, mAp, save_path=pr_path)


def get_plot_curves(title, labels, logs):
    # generate history plot for metrics (loss, mAp ...)
    plt.style.use("seaborn-v0_8-darkgrid")
    fig = plt.figure(figsize=(10, 6))
    all_values = []
    for label, values in zip(labels, logs):
        x = range(1, len(values) + 1)
        plt.plot(
            x,
            values,
            label=label,
            marker="o",
            linewidth=2,
            markersize=4,
        )
        all_values.extend(values)
    min_val = min(all_values)
    max_val = max(all_values)
    padding = (max_val - min_val) * 0.1
    plt.ylim(min_val - padding, max_val + padding)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Value", fontsize=12)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.legend(fontsize=11)
    return fig


def save_train_result(save_dir, history, time):
    # save history metric plot
    loss_labels = ["loss_train", "loss_val"]
    loss_fig = get_plot_curves(
        "Loss", loss_labels, [history[label] for label in loss_labels]
    )
    lr_label = "lr"
    lr_fig = get_plot_curves("LR", [lr_label], [history[lr_label]])
    map_label = "mAp_val"
    map_fig = get_plot_curves("mAp", [map_label], [history[map_label]])
    loss_fig.savefig(os.path.join(save_dir, "loss.png"))
    lr_fig.savefig(os.path.join(save_dir, "lr.png"))
    map_fig.savefig(os.path.join(save_dir, "mAp.png"))
    # save time
    file_path = os.path.join(save_dir, "train_result.txt")
    with open(file_path, "w") as f:
        f.write(f"Time: {time}")
    return


def save_predictions_to_txt(
    pred_confs, pred_boxes, boxs_default, img_name="", save_path=""
):
    # save predictions of one image, with confidence > threshold 0.5
    class_names = ["cat", "dog", "person"]  # Excluding background
    threshold = 0.5
    predictions = []

    # convert box coords
    boxes_decode = decode_boxes(pred_boxes, boxs_default[:, 0:4])
    boxes_xyxy = xywh_to_xxyy(boxes_decode)
    x_min, y_min, x_max, y_max = boxes_xyxy.T

    # collect all valid predictions
    for box_idx in range(len(pred_confs)):
        for class_idx in range(3):  # exclude background
            conf = pred_confs[box_idx, class_idx]
            if conf > threshold:
                predictions.append(
                    {
                        "class_id": class_idx,
                        "class_name": class_names[class_idx],
                        "confidence": conf,
                        "x_min": x_min[box_idx],
                        "y_min": y_min[box_idx],
                        "x_max": x_max[box_idx],
                        "y_max": y_max[box_idx],
                    }
                )

    # Save to file
    file_exists = os.path.exists(save_path)
    with open(save_path, "a") as f:
        if not file_exists:
            f.write(
                "# Format: class_id class_name confidence x_min y_min x_max y_max\n"
            )
        f.write(f"\n# Image: {img_name}\n")
        if len(predictions) == 0:
            f.write("# No detections\n")
        else:
            for pred in predictions:
                f.write(
                    f"{img_name} "
                    f"{pred['class_id']} {pred['class_name']} "
                    f"{pred['confidence']:.4f} "
                    f"{pred['x_min']:.4f} {pred['y_min']:.4f} "
                    f"{pred['x_max']:.4f} {pred['y_max']:.4f}\n"
                )

    return


def load_model(model, model_path):
    model.load_state_dict(torch.load(model_path))
