import torch
import numpy as np
import matplotlib.pyplot as plt
from model.SAMGraphTransformer import LineGraph2Road

from dataset.spacenet import  SpacenetDataset
from dataset.cityscale import  CityScaleDataset
from dataset.globalscale import  GlobalScaleDataset, graph_collate_fn

from torch.utils.data import DataLoader
from torchvision import transforms
import argparse
from torchmetrics.classification import BinaryJaccardIndex, F1Score, BinaryPrecisionRecallCurve
import yaml
from addict import Dict
from torch import nn
from tqdm import tqdm

def load_config(path):
    with open(path) as file:
        config_dict = yaml.safe_load(file)
    return Dict(config_dict)


def find_best_threshold(pr_curve_metric, category):
    print(f'======= {category} ======')   
    precision, recall, thresholds = pr_curve_metric.compute()
    
    f1_scores = 2 * (precision * recall) / (precision + recall)
    best_threshold_index = torch.argmax(f1_scores)
    best_threshold = thresholds[best_threshold_index]
    best_precision = precision[best_threshold_index]
    best_recall = recall[best_threshold_index]
    best_f1 = f1_scores[best_threshold_index]
    print(f'Best threshold {best_threshold}, P={best_precision} R={best_recall} F1={best_f1}',flush=True)
        
        

def main(args):
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        current_device = torch.cuda.current_device()
        print(f"Using CUDA device: {torch.cuda.get_device_name(current_device)}")
    except: 
        pass


    if config.DATASET == 'spacenet':
        val_ds = SpacenetDataset(config, is_train = False, is_val = True)
    elif config.DATASET == 'cityscale':
        val_ds = CityScaleDataset(config, is_train = False, is_val = True)

    elif config.DATASET == 'globalscale':
        val_ds = GlobalScaleDataset(config, is_train = False, is_val = True, subpart=True , out_domain=args.out_domain)


    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=config.DATA_WORKER_NUM,
        pin_memory=True,
        collate_fn=graph_collate_fn
    )

    model = LineGraph2Road(config).to(device)

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs!")
        model = nn.DataParallel(model)

    model.load_state_dict(torch.load(args.model_path))
    model.eval()

    keypoint_pr_curve_l = BinaryPrecisionRecallCurve(ignore_index=-1).to(device)
    road_pr_curve_l = BinaryPrecisionRecallCurve(ignore_index=-1).to(device)
    overpass_pr_curve_l = BinaryPrecisionRecallCurve(ignore_index=-1).to(device)

    topo_pr_curve = BinaryPrecisionRecallCurve(ignore_index=-1).to(device)

    with torch.no_grad():
        print(len(val_loader))
        for batch in tqdm(val_loader):
            if config.DATASET in  ["spacenet", "cityscale","globalscale"] :
                rgb, keypoint_mask_l, road_mask_l = batch['rgb'], batch['keypoint_mask_l'], batch['road_mask_l']

                if config.OVERPASS:
                    overpass_mask_l = batch['overpass_mask_l']
                    gt_masks = torch.stack([keypoint_mask_l, road_mask_l,overpass_mask_l], dim=3)
                else:
                    gt_masks = torch.stack([keypoint_mask_l, road_mask_l], dim=3)

            topo_gt= batch['connected'].to(torch.int32)
            graph_points, pairs = batch['graph_points'], batch['pairs']
            valid =  batch['valid']
            line_edges =  batch['line_edges']
                    
            graph_points = graph_points.to(device) 
            pairs = pairs.to(device) 
            valid = valid.to(device) 
            line_edges = line_edges.to(device) 

        
            rgb = rgb.to(device)
            gt_masks = gt_masks.to(device) 
            topo_gt = topo_gt.to(device) 

            outputs, topo_logits, topo_scores,  topo_gt_cut =  model(rgb, graph_points, pairs, topo_gt, valid, line_edges)

            mask_scores = torch.sigmoid(outputs)
            pred_mask = torch.sigmoid(outputs) 
            pred_mask = pred_mask.squeeze().cpu().numpy()

            keypoint_pr_curve_l.update(mask_scores[..., 0], keypoint_mask_l.to(device).to(torch.int32))
            road_pr_curve_l.update(mask_scores[..., 1], road_mask_l.to(device).to(torch.int32))
            if config.OVERPASS:
                overpass_pr_curve_l.update(mask_scores[..., 2], overpass_mask_l.to(device).to(torch.int32))

 
            if config.TRAIN_END2END:
                topo_pr_curve.update(topo_scores, topo_gt_cut.unsqueeze(-1).to(device).to(torch.int32))
            torch.cuda.empty_cache()
    
    print('======= Finding best thresholds ======')
    find_best_threshold(keypoint_pr_curve_l, 'keypoint_l')
    keypoint_pr_curve_l.reset()
    find_best_threshold(road_pr_curve_l, 'road_l')
    road_pr_curve_l.reset()
    if config.OVERPASS:
        find_best_threshold(overpass_pr_curve_l, 'overpass_l')
        overpass_pr_curve_l.reset()
    if config.TRAIN_END2END:
        find_best_threshold(topo_pr_curve, 'topo')
        topo_pr_curve.reset()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test a Segmentation Model')
    parser.add_argument("--config", default=None, help="config file (.yml) containing the hyper-parameters for training. ")
    parser.add_argument('--model_path', type=str, required=True, help='Path to the trained model checkpoint')
    parser.add_argument("--country", default=None)
    parser.add_argument('--out_domain', default=False, action='store_true')

    args = parser.parse_args()
    main(args)
