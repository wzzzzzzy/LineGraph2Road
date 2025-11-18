import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from model.SAMGraphTransformer import LineGraph2Road

from dataset.spacenet import  SpacenetDataset, graph_collate_fn
from dataset.cityscale import  CityScaleDataset
from dataset.globalscale import  GlobalScaleDataset

from torch import nn
import argparse
import yaml
from addict import Dict
from datetime import datetime
import os
from torchmetrics.classification import BinaryJaccardIndex, F1Score, BinaryPrecisionRecallCurve
from tqdm import tqdm




def load_config(path):
    with open(path) as file:
        config_dict = yaml.safe_load(file)
    return Dict(config_dict)

def main(args):
    config = load_config(args.config)
    
    try:
        current_device = torch.cuda.current_device()
        print(f"Using CUDA device: {torch.cuda.get_device_name(current_device)}")
    except: 
        pass


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if config.DATASET == "spacenet":

        train_ds = SpacenetDataset(config, is_train = True)
        val_ds = SpacenetDataset(config,  is_train = False, is_val = True)
    elif config.DATASET == "cityscale":

        train_ds = CityScaleDataset(config, is_train = True)
        val_ds = CityScaleDataset(config,  is_train = False, is_val = True)
 
    elif config.DATASET == "globalscale":

        train_ds = GlobalScaleDataset(config, is_train = True)
        val_ds = GlobalScaleDataset(config,  is_train = False, is_val = True)



    train_loader = DataLoader(
        train_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.DATA_WORKER_NUM,
        pin_memory=True,
        collate_fn = graph_collate_fn
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.DATA_WORKER_NUM,
        pin_memory=True,
        collate_fn = graph_collate_fn 
    )




    model = LineGraph2Road(config).to(device)

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs!")
        model = nn.DataParallel(model)
        
    if args.model_path:
        model.load_state_dict(torch.load(args.model_path))

    criterion = nn.BCEWithLogitsLoss()  
    mse_loss = nn.MSELoss()

    param_dicts = []

    encoder_params = {
        'params': [p for k, p in model.named_parameters() if 'image_encoder' in k],
        'lr': config.BASE_LR * config.ENCODER_LR_FACTOR,
    }
    param_dicts.append(encoder_params)

    fc_params = {
        'params': [p for k, p in model.named_parameters() if 'beta_fc'  in k or 'gamma_fc' in k],
        'lr': config.BASE_LR * config.ENCODER_LR_FACTOR,
    }
    param_dicts.append(fc_params)
   
    other_params = {
        'params': [p for k, p in model.named_parameters() if 'image_encoder' not in k and 'beta_fc' not in k and 'gamma_fc' not in k],
        'lr': config.BASE_LR
    }
    param_dicts.append(other_params)

   

    optimizer = torch.optim.Adam(param_dicts)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,  milestones=[9,], gamma=0.1)
    if args.model_path:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,  milestones=[0,], gamma=0.1)





    os.makedirs(f"/scratch/users/xxxxxx/my_ckpt/{config.DATASET}_{args.name}/", exist_ok=True)


    best_val_loss = float("inf")
    best_val_loss_epoch = -1

    num_epochs = config.TRAIN_EPOCHS
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for batch in tqdm(train_loader):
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

            optimizer.zero_grad()
            outputs, topo_logits, _,  topo_gt_cut =  model(rgb, graph_points, pairs, topo_gt, valid, line_edges)

            loss = criterion(outputs, gt_masks) 

 
            if config.TRAIN_END2END:
                loss += 0.1 * criterion(topo_logits, topo_gt_cut.unsqueeze(-1).to(torch.float32))



            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader)}")
        scheduler.step()

        model.eval()
        val_loss = 0.0


        keypoint_iou_l = BinaryJaccardIndex(threshold=0.5).to(device)
        road_iou_l = BinaryJaccardIndex(threshold=0.5).to(device)
        overpass_iou_l = BinaryJaccardIndex(threshold=0.5).to(device)
        
        topo_f1 = F1Score(task='binary', threshold=0.5, ignore_index=-1).to(device)


        with torch.no_grad():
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


                loss = criterion(outputs, gt_masks) 
       

                if config.TRAIN_END2END:
                    loss += 0.1 * criterion(topo_logits, topo_gt_cut.unsqueeze(-1).to(torch.float32))
                
                        

                mask_scores = torch.sigmoid(outputs)

                
                val_loss += loss.item()

                keypoint_iou_l.update(mask_scores[..., 0], keypoint_mask_l.to(device))
                road_iou_l.update(mask_scores[..., 1], road_mask_l.to(device))
                if config.OVERPASS:
                    overpass_iou_l.update(mask_scores[..., 2], overpass_mask_l.to(device))


                if config.TRAIN_END2END:
                    topo_f1.update(topo_scores, topo_gt_cut.unsqueeze(-1).to(device))
            
            my_keypoint_iou_l = keypoint_iou_l.compute()
            my_road_iou_l = road_iou_l.compute()
            my_overpass_iou_l = overpass_iou_l.compute()
                
            
            print("keypoint_iou_l", my_keypoint_iou_l)
            print("road_iou", my_road_iou_l)
            
            keypoint_iou_l.reset()
            road_iou_l.reset()
            if config.OVERPASS:
                print("overpass_iou", my_overpass_iou_l)
                overpass_iou_l.reset()

            
            if config.TRAIN_END2END:
                my_topo_f1 = topo_f1.compute()
                print("topo_f1", my_topo_f1)
                topo_f1.reset()

            print(f"Epoch [{epoch+1}/{num_epochs}], Validation Loss: {val_loss/len(val_loader)}")
        
        if val_loss < best_val_loss :
            best_val_loss = val_loss
            best_val_loss_epoch = epoch

        torch.save(model.state_dict(), f"/scratch/users/xxxxxx/my_ckpt/{config.DATASET}_{args.name}/model-{epoch}.pth")
        print("now best epoch is ", best_val_loss_epoch, flush = True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train a Segmentation Model')
    parser.add_argument("--config", default=None, help="config file (.yml) containing the hyper-parameters for training. ")
    parser.add_argument("--country", default='all')
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument('--name', type=str, default='test', help='Path to save the trained model')
    
    args = parser.parse_args()
    main(args)
