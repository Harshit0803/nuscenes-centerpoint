from __future__ import annotations

import numpy as np
import torch

from nuscenes_pointpillars.inference.nms import rotated_bev_iou

DEFAULT_CLASSES = ["car", "pedestrian", "barrier", "truck"]


class DetectionEvaluator:
    """Accumulate detections and GTs across samples; compute PASCAL VOC AP per class.

    Usage:
        ev = DetectionEvaluator()
        for sample in val_loader:
            ev.update(pred_boxes, pred_scores, pred_class_ids, gt_boxes, gt_class_ids)
        results = ev.compute()  # {"car": 0.xx, ..., "mAP": 0.xx}

    Note: Uses minimum precision at duplicate recall levels (not PASCAL VOC monotone envelope).
    AP values will be lower than torchmetrics/COCO-style tools for the same predictions.
    """

    def __init__(
        self,
        num_classes: int = 4,
        class_names: list[str] | None = None,
    ) -> None:
        self.num_classes = num_classes
        self.class_names = class_names if class_names is not None else DEFAULT_CLASSES[:num_classes]
        # Per-class: list of (score: float, is_tp: bool)
        self._detections: list[list[tuple[float, bool]]] = [[] for _ in range(num_classes)]
        # Per-class total GT count (recall denominator)
        self._num_gt: list[int] = [0] * num_classes

    def update(
        self,
        pred_boxes: torch.Tensor,      # (K, 7)
        pred_scores: torch.Tensor,     # (K,)
        pred_class_ids: torch.Tensor,  # (K,) long
        gt_boxes: torch.Tensor,        # (M, 7)
        gt_class_ids: torch.Tensor,    # (M,) long
        iou_thresh: float = 0.5,
    ) -> None:
        """Match predictions to GT for one sample. Accumulate (score, is_tp) per class."""
        for cls_idx in range(self.num_classes):
            pred_mask = pred_class_ids == cls_idx
            gt_mask = gt_class_ids == cls_idx

            cls_pred_boxes = pred_boxes[pred_mask]    # (Kc, 7)
            cls_pred_scores = pred_scores[pred_mask]  # (Kc,)
            cls_gt_boxes = gt_boxes[gt_mask]          # (Mc, 7)

            self._num_gt[cls_idx] += int(cls_gt_boxes.shape[0])

            if cls_pred_boxes.shape[0] == 0:
                continue

            # Sort predictions by score descending (greedy matching: best score wins)
            order = cls_pred_scores.argsort(descending=True)
            cls_pred_boxes = cls_pred_boxes[order]
            cls_pred_scores = cls_pred_scores[order]

            matched_gt: set[int] = set()
            for i in range(cls_pred_boxes.shape[0]):
                best_iou = 0.0
                best_j = -1
                for j in range(cls_gt_boxes.shape[0]):
                    if j in matched_gt:
                        continue
                    iou = rotated_bev_iou(cls_pred_boxes[i].cpu(), cls_gt_boxes[j].cpu())
                    if iou > best_iou:
                        best_iou = iou
                        best_j = j

                is_tp = best_iou >= iou_thresh and best_j >= 0
                if is_tp:
                    matched_gt.add(best_j)
                self._detections[cls_idx].append((cls_pred_scores[i].item(), is_tp))

    def compute(self) -> dict[str, float]:
        """Compute per-class AP (trapezoid area under PR curve) and mAP.

        Uses minimum precision at duplicate recall levels — values will differ from
        PASCAL VOC envelope variant.
        """
        results: dict[str, float] = {}
        ap_values: list[float] = []

        for cls_idx, cls_name in enumerate(self.class_names):
            n_gt = self._num_gt[cls_idx]
            dets = self._detections[cls_idx]

            if n_gt == 0 or not dets:
                results[cls_name] = 0.0
                ap_values.append(0.0)
                continue

            # Sort by score descending, build cumulative TP/FP arrays
            dets_sorted = sorted(dets, key=lambda x: x[0], reverse=True)
            tp_arr = np.array([1.0 if d[1] else 0.0 for d in dets_sorted])

            cum_tp = np.cumsum(tp_arr)
            cum_fp = np.cumsum(1.0 - tp_arr)

            precision = cum_tp / (cum_tp + cum_fp)
            recall = cum_tp / float(n_gt)

            # Prepend sentinel (precision=1, recall=0) for clean trapezoid start.
            precision = np.concatenate([[1.0], precision])
            recall = np.concatenate([[0.0], recall])

            # AP = weighted mean of precision at each unique recall threshold, where
            # the weight is the recall increment. For duplicate recall values (FPs after
            # all GTs matched), take the MINIMUM precision at that recall level so that
            # FPs degrade AP regardless of detection score ordering.
            unique_recalls = np.unique(recall)
            # last occurrence at each recall level captures the degraded precision from FPs
            _, last_idx = np.unique(recall[::-1], return_index=True)
            last_idx = len(recall) - 1 - last_idx

            prec_at_unique = precision[last_idx]
            ap = float(np.trapz(prec_at_unique, unique_recalls))
            results[cls_name] = ap
            ap_values.append(ap)

        results["mAP"] = float(np.mean(ap_values))
        return results
