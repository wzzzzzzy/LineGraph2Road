import torch
import numpy as np
import matplotlib.pyplot as plt
from model.SAMGraphTransformer import LineGraph2Road

from dataset.spacenet import SpacenetDataset, get_patch_info_one_img, spacenet_dataset_data_partition
from dataset.cityscale import CityScaleDataset, get_patch_info_one_img, cityscale_data_partition
from dataset.globalscale import GlobalScaleDataset, get_patch_info_one_img, globalscale_data_partition
from torch.utils.data import DataLoader
from torchvision import transforms
import argparse
import yaml
from addict import Dict
import os
import time
import cv2
from torch import nn
from inference_util import extract_graph_points, get_pairs_within_distance, extract_graph_points_sam, extract_graph_points_overpass
import pickle
from collections import defaultdict

def read_rgb_img(path):
    bgr = cv2.imread(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb

def load_config(path):
    with open(path) as file:
        config_dict = yaml.safe_load(file)
    return Dict(config_dict)

def crop_img_patch(img, x0, y0, x1, y1):
    return img[y0:y1, x0:x1, :]


def get_batch_img_patches(img, batch_patch_info, config):
    patches = []
    for _, (x0, y0), (x1, y1) in batch_patch_info:
        patch = crop_img_patch(img, x0, y0, x1, y1)
        if config.PATCH_SIZE != 1024:
            patch = cv2.resize(patch, (1024, 1024), interpolation=cv2.INTER_CUBIC)
        patches.append(torch.tensor(patch, dtype=torch.float32))
    batch = torch.stack(patches, 0).contiguous()
    return batch


def infer_one_img(net, img, config, device):
    image_size = img.shape[0]


    batch_size = config.INFER_BATCH_SIZE
    all_patch_info = get_patch_info_one_img( 0, image_size, config.SAMPLE_MARGIN, config.PATCH_SIZE, config.INFER_PATCHES_PER_EDGE)
    patch_num = len(all_patch_info)
    batch_num = (
        patch_num // batch_size
        if patch_num % batch_size == 0
        else patch_num // batch_size + 1
    )

    h = int(img.shape[0] * 1024 / config.PATCH_SIZE)  if config.PATCH_SIZE != 1024 else img.shape[0]
    w = int(img.shape[1] * 1024 / config.PATCH_SIZE)  if config.PATCH_SIZE != 1024 else img.shape[1]
    fused_keypoint_mask = torch.zeros((h,w), dtype=torch.float32).to(device, non_blocking=False)
    fused_road_mask = torch.zeros((h,w), dtype=torch.float32).to(device, non_blocking=False)
    fused_overpass_mask = torch.zeros((h,w), dtype=torch.float32).to(device, non_blocking=False)
    pixel_counter = torch.zeros((h,w), dtype=torch.float32).to(device, non_blocking=False)



    img_features = []
    img_list = []

    start_seconds = time.time()
            

    for batch_index in range(batch_num):
        offset = batch_index * batch_size
        batch_patch_info = all_patch_info[offset : offset + batch_size]
        batch_img_patches = get_batch_img_patches(img, batch_patch_info, config )


        with torch.no_grad():
            batch_img_patches = batch_img_patches.to(device, non_blocking=False)


            
            if torch.cuda.device_count() > 1:
                output, feature = net.module.infer(batch_img_patches)

            else:
                output , feature= net.infer(batch_img_patches)
            mask = torch.sigmoid(output)

            img_features.append(feature)
            img_list.append(batch_img_patches)

        for patch_index, patch_info in enumerate(batch_patch_info):
            _, (x0, y0), (x1, y1) = patch_info
            x0 = int(x0 * 1024 / config.PATCH_SIZE)
            y0 = int(y0 * 1024 / config.PATCH_SIZE)
            x1 = int(x1 * 1024 / config.PATCH_SIZE)
            y1 = int(y1 * 1024 / config.PATCH_SIZE)


            keypoint_patch, road_patch = mask[patch_index, :, :, 0], mask[patch_index, :, :, 1]
            if config.OVERPASS:
                overpass_patch = mask[patch_index, :, :, 2]

            fused_keypoint_mask[y0:y1, x0:x1] += keypoint_patch
            fused_road_mask[y0:y1, x0:x1] += road_patch
            if config.OVERPASS:
                fused_overpass_mask[y0:y1, x0:x1] += overpass_patch

            pixel_counter[y0:y1, x0:x1] += torch.ones((y1-y0, x1-x0), dtype=torch.float32, device=device)
    
    end_seconds = time.time()
    print("SAM", (end_seconds - start_seconds))
    

    fused_keypoint_mask /= pixel_counter
    fused_road_mask /= pixel_counter
    fused_overpass_mask /= pixel_counter


    fused_keypoint_mask = (fused_keypoint_mask * 255).to(torch.uint8).cpu().numpy()
    fused_road_mask = (fused_road_mask * 255).to(torch.uint8).cpu().numpy()
    fused_overpass_mask = (fused_overpass_mask * 255).to(torch.uint8).cpu().numpy()


    if not config.TRAIN_END2END:
        return fused_keypoint_mask, fused_road_mask, fused_road_mask, {}, []
    
    if args.sam_nms:
        kps = extract_graph_points_sam(fused_keypoint_mask, fused_road_mask, config)
    else:
        if config.OVERPASS:
            kps, _ = extract_graph_points_overpass(fused_keypoint_mask, fused_road_mask, fused_overpass_mask, config)
        else:
            kps = extract_graph_points(fused_keypoint_mask, fused_road_mask, config)
    


    
    

    graph_points, pairs = get_pairs_within_distance(kps, config.NEIGHBOR_RADIUS * 1024 / config.PATCH_SIZE )

    graph_points = graph_points * config.PATCH_SIZE / 1024


    if len(pairs) == 0:
        print("Empty graph")
        if config.OVERPASS:
            return fused_keypoint_mask, fused_road_mask, fused_overpass_mask, {}, graph_points
        return fused_keypoint_mask, fused_road_mask, {}, graph_points

    edges = {}
    pairs_copy = pairs.copy()
    i_indices = np.array(pairs[:, 0], dtype=int)
    j_indices =  np.array(pairs[:, 1], dtype=int)


    start_seconds = time.time()
    for batch_index in range(batch_num):
        offset = batch_index * batch_size
        batch_patch_info = all_patch_info[offset : offset + batch_size]

        max_pair = 0
        max_line = 0
        pairs_list = []
        points = []
        line_edges_list = []

        
        

        for patch_info in batch_patch_info:
            
            _, (begin_x, begin_y), (end_x, end_y) = patch_info

            x_coords = graph_points[:, 0]
            y_coords = graph_points[:, 1]


            valid_mask = (
                (x_coords[i_indices] >= begin_x) & (x_coords[i_indices] <= end_x) & (y_coords[i_indices] >= begin_y) & (y_coords[i_indices] <= end_y) &
                (x_coords[j_indices] >= begin_x) & (x_coords[j_indices] <= end_x) & (y_coords[j_indices] >= begin_y) & (y_coords[j_indices] <= end_y)
            )

            

            pairs = pairs_copy[valid_mask,:]
            if len(pairs) >= 0:
                pairs_list.append(pairs)
                max_pair = max(max_pair, len(pairs))

                patch_points = graph_points - np.array([[begin_x, begin_y]], dtype=graph_points.dtype)
                patch_points = patch_points * 1024 / config.PATCH_SIZE
                patch_points= np.clip(patch_points, 0, 1024)
                
                points.append(patch_points)

                node2edge = defaultdict(list)
                for i, e in enumerate(pairs):
                    node2edge[e[0]].append(i)
                    node2edge[e[1]].append(i)

                line_edges = []
                for n in node2edge:
                    for i in node2edge[n]:
                        for j in node2edge[n]:
                            if i!=j:
                                line_edges.append([i,j])
                line_edges = np.array(line_edges, dtype=np.int64)
                max_line = max(max_line, len(line_edges))
                line_edges_list.append(line_edges)
        if max_pair == 0:
            continue

        padded = []
        valid = []
        for x in pairs_list:
            pad_num = max_pair - x.shape[0]
            padded_x = torch.concat([torch.tensor(x),torch.tensor(torch.zeros(pad_num, 2), dtype=torch.int64) ], dim=0)
            padded.append(padded_x)
            padded_valid = torch.concat([torch.ones(x.shape[0], dtype = torch.bool), torch.zeros(pad_num, dtype = torch.bool)], dim=0)
            valid.append(padded_valid)
        final_pairs = torch.stack(padded, dim=0)
        final_valid = torch.stack(valid, dim=0)

        padded = []
        for x in line_edges_list:
            pad_num = max_line - x.shape[0]
            padded_x = torch.concat([torch.tensor(x),torch.tensor(-torch.ones(pad_num, 2), dtype=torch.int64) ], dim=0)
            padded.append(padded_x)
        final_line_edges = torch.stack(padded, dim=0)

        batch_features = img_features[batch_index]
        batch_image = img_list[batch_index]
        batch_points = torch.tensor(np.array(points), dtype=int).to(device)
        batch_pairs = final_pairs.to(device)
        batch_valid = final_valid.to(device)
        final_line_edges = final_line_edges.to(device)

        if torch.cuda.device_count() > 1:
            model = net.module
        else:
            model = net
        

        
        with torch.no_grad():
            batch_image = batch_image.permute(0, 3, 1, 2)

            topo_logits, _ = model.topo_net(batch_image, batch_features, batch_points, batch_pairs, batch_valid, batch_valid, final_line_edges)
            topo_scores = torch.sigmoid(topo_logits)
        
        offset = 0
        for b in range(len(pairs_list)):
            for n in range(len(pairs_list[b])):
                i, j  = pairs_list[b][n, :]
                edge_score = topo_scores[offset + n].item()
                assert 0.0 <= edge_score <= 1.0
                if (i,j) not in edges:
                    edges[(i,j)] = [0, 0]
                edges[(i,j)][0] += edge_score
                edges[(i,j)][1] += 1
            offset += len(pairs_list[b])
    end_seconds = time.time()
    print("GT", (end_seconds - start_seconds))
        
    p = {}
        
    for i,j in edges:
        if i == j:
            continue

        if edges[(i,j)][0]/edges[(i,j)][1] > config.TOPO_THRESHOLD:
            

            if tuple(graph_points[i]) not in p:
                p[tuple(graph_points[i])] = []
            p[tuple(graph_points[i])].append(tuple(graph_points[j]))
            if tuple(graph_points[j]) not in p:
                p[tuple(graph_points[j])] = []
            p[tuple(graph_points[j])].append(tuple(graph_points[i]))
    
    for k in p:
        p[k] = list(set(p[k]))
    if config.OVERPASS:
        return fused_keypoint_mask, fused_road_mask, fused_overpass_mask, p, graph_points


    return fused_keypoint_mask, fused_road_mask, p, graph_points



def main(args):
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    model = LineGraph2Road(config).to(device)

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    
        

    ckpt_state_dict = torch.load(args.model_path)

    if torch.cuda.device_count() == 1:

        new_state_dict = {}
        for k, v in ckpt_state_dict.items():
            name = k[7:] if k.startswith('module.') else k 
            new_state_dict[name] = v
        ckpt_state_dict = new_state_dict




    matched_names = []
    mismatch_names = []
    state_dict_to_load = {}


    for k, v in model.state_dict().items():
        print(k)
        if k in ckpt_state_dict and v.shape == ckpt_state_dict[k].shape:
            matched_names.append(k)
            state_dict_to_load[k] = ckpt_state_dict[k]
        else:
            mismatch_names.append(k)
    print(mismatch_names)
    print(model.named_parameters())

    model.load_state_dict(state_dict_to_load)
    model.eval()

    if config.DATASET == 'spacenet':
        _, _, test_img_indices = spacenet_dataset_data_partition()

        dir_root = f'/scratch/users/xxxxxx/RGB_1.0_meter/'
        rgb_pattern = dir_root+'{}__rgb.png'


    elif config.DATASET == 'cityscale':
        _, _, test_img_indices = cityscale_data_partition()

        dir_root = '/scratch/users/xxxxxx/20cities/'
        rgb_pattern = dir_root + 'region_{}_sat.png'

    elif config.DATASET == 'globalscale':
        _, _, test_img_indices, _ = globalscale_data_partition()

        dir_root = '/scratch/users/xxxxxx/globalscale/all/'
        rgb_pattern = dir_root + 'region_{}_sat.png'

        if args.out_domain: 
            _, _, _, test_img_indices = globalscale_data_partition()
            dir_root = '/scratch/users/xxxxxx/globalscale/all/out_of_domain/'
            rgb_pattern = dir_root + 'region_{}_sat.png'


    checkpoint = args.model_path
    checkpoint_name = checkpoint.split('/')
    last_n = checkpoint_name[-1].split(".")[0]
    output_dir = f'{args.output_dir}/{args.country}_{checkpoint_name[-2]}_{last_n}'
    if config.OVERPASS:
        output_dir = output_dir + f'_{config.OVER_NMS_RADIUS}'
    if args.sam_nms:
        output_dir = output_dir +"_sam_nms"
    if args.out_domain:
        output_dir = output_dir +"_out_domain"
    if args.config.endswith("8x8.yaml"):
        output_dir = output_dir +"_8x8"
    if args.config.endswith("4x4.yaml"):
        output_dir = output_dir +"_4x4"
    if args.config.endswith("5x5.yaml"):
        output_dir = output_dir +"_5x5"
    if config.NMS_UNIFORM:
        output_dir = output_dir +"uniform"

    mask_save_dir = os.path.join(output_dir, 'mask')
    os.makedirs(mask_save_dir, exist_ok=True)
    graph_save_dir = os.path.join(output_dir, 'graph')
    os.makedirs(graph_save_dir, exist_ok = True)


    total_inference_seconds = 0.0
    model.eval()
    with torch.no_grad():
        for img_id in test_img_indices[args.start:args.end]:
            print(f'Processing {img_id}')

            if not os.path.exists(rgb_pattern.format(img_id)):
                print(f'Skip {img_id}')
                continue
            # if os.path.exists(os.path.join(graph_save_dir, f'{img_id}__point.pkl')):
            #     continue

            img = read_rgb_img(rgb_pattern.format(img_id))

            start_seconds = time.time()
            if config.OVERPASS:
                fused_keypoint_mask, fused_road_mask, fused_overpass_mask,  p, graph_points= infer_one_img(model, img, config, device)
            else:
                fused_keypoint_mask, fused_road_mask,  p, graph_points= infer_one_img(model, img, config, device)

            end_seconds = time.time()
            total_inference_seconds += (end_seconds - start_seconds)


            
            cv2.imwrite(os.path.join(mask_save_dir, f'{img_id}_road.png'), fused_road_mask)
            cv2.imwrite(os.path.join(mask_save_dir, f'{img_id}_itsc.png'), fused_keypoint_mask)
            if config.OVERPASS:
                cv2.imwrite(os.path.join(mask_save_dir, f'{img_id}_overpass.png'), fused_overpass_mask)
            

            with open(os.path.join(graph_save_dir, f'{img_id}__graph.pkl'), 'wb') as file:
                pickle.dump(p, file)
            with open(os.path.join(graph_save_dir, f'{img_id}__point.pkl'), 'wb') as file:
                pickle.dump(graph_points, file)
    print(len(test_img_indices[args.start:args.end]), total_inference_seconds)
                
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test a Segmentation Model')
    parser.add_argument("--config", default=None, help="config file (.yml) containing the hyper-parameters for training. ")
    parser.add_argument('--model_path', type=str, required=True, help='Path to the trained model checkpoint')
    parser.add_argument("--country", default=None)
    parser.add_argument("--output_dir", default="/scratch/users/xxxxxx/my_sam_res/")
    parser.add_argument('--sam_nms', default=False, action='store_true')
    parser.add_argument('--out_domain', default=False, action='store_true')


    parser.add_argument('--start', default=0, type=int)
    parser.add_argument('--end', default=1000, type=int)

    args = parser.parse_args()
    main(args)
