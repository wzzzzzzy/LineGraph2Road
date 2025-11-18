import torch
# from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import cv2
import json
import numpy as np
import pickle
import math
import random
from torch_geometric.data import Data, Dataset
from collections import defaultdict

def graph_collate_fn(batch):
    keys = batch[0].keys()
    collated = {}

    tensors = [item['graph_points'] for item in batch]
    max_point_num = max([x.shape[0] for x in tensors])
    padded = []
    for x in tensors:
        pad_num = max_point_num - x.shape[0]
        padded_x = torch.concat([x, torch.zeros(pad_num, 2)], dim=0)
        padded.append(padded_x)
    collated['graph_points'] = torch.stack(padded, dim=0)

    tensors = [item['line_edges'] for item in batch]
    max_line_edges_num = max([x.shape[0] for x in tensors])
    padded = []
    for x in tensors:
        pad_num = max_line_edges_num - x.shape[0]
        padded_x = torch.concat([x,torch.tensor(-torch.ones(pad_num, 2), dtype=torch.int64) ], dim=0)
        padded.append(padded_x)
    collated['line_edges'] = torch.stack(padded, dim=0)

    tensors = [item['pairs'] for item in batch]
    max_pair_num = max([x.shape[0] for x in tensors])
    padded = []
    for x in tensors:
        pad_num = max_pair_num - x.shape[0]
        padded_x = torch.concat([x,torch.tensor(torch.zeros(pad_num, 2), dtype=torch.int64) ], dim=0)
        padded.append(padded_x)
    collated['pairs'] = torch.stack(padded, dim=0)

    for key in keys:
        if key == 'graph_points':
            continue
        elif key== 'pairs':
            continue
        elif key== 'line_edges':
            continue
        elif key in ['connected','valid']:
            tensors = [item[key] for item in batch]
            padded = []
            for x in tensors:
                pad_num = max_pair_num - x.shape[0]
                padded_x = torch.concat([x, torch.zeros(pad_num, dtype = torch.bool)], dim=0)
                padded.append(padded_x)
            collated[key] = torch.stack(padded, dim=0)
        else:
            collated[key] = torch.stack([item[key] for item in batch], dim=0)
    return collated

def read_rgb_img(path):
    bgr = cv2.imread(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb

def spacenet_dataset_data_partition():
    with open(f'/scratch/users/xxxxxx/extract_dataset/spacenet_data_split.json','r') as jf:
        data_list = json.load(jf)
    train_list = data_list['train']
    val_list = data_list['validation']
    test_list = data_list['test']
    return train_list, val_list, test_list

def get_patch_info_one_img(image_index, image_size, sample_margin, patch_size, patches_per_edge):
    patch_info = []
    sample_min = sample_margin
    sample_max = image_size - (patch_size + sample_margin)
    eval_samples = np.linspace(start=sample_min, stop=sample_max, num=patches_per_edge)
    eval_samples = [round(x) for x in eval_samples]
    for x in eval_samples:
        for y in eval_samples:
            patch_info.append(
                (image_index, (x, y), (x + patch_size, y + patch_size))
            )
    return patch_info

        
def rotate_pts(nmsed_points, x0, y0, rot_index, config):

    nmsed_points -= np.array([x0, y0])[np.newaxis, :]

    nmsed_point_num = nmsed_points.shape[0]
    nmsed_points = np.concatenate([nmsed_points, np.ones((nmsed_point_num, 1), dtype=nmsed_points.dtype)], axis=1)
    trans = np.array([
        [1, 0, -0.5 * config.PATCH_SIZE],
        [0, 1, -0.5 * config.PATCH_SIZE],
        [0, 0, 1],
    ], dtype=np.float32)

    rot = np.array([
        [0, 1, 0],
        [-1, 0, 0],
        [0, 0, 1],
    ], dtype=np.float32)
    nmsed_points = nmsed_points @ trans.T @ np.linalg.matrix_power(rot.T, rot_index) @ np.linalg.inv(trans.T)
    nmsed_points = nmsed_points[:, :2]
            
    noise_scale = 1.0 
    nmsed_points += np.random.normal(0.0, noise_scale, size=nmsed_points.shape)

    return nmsed_points


class SpacenetDataset(Dataset):
    def __init__(self, config, is_train, transform=None, is_val = False, subpart = False):

        self.transform = transform
        self.config = config

        self.IMAGE_SIZE = 400
        self.SAMPLE_MARGIN = 0

        dir_root = f'/scratch/users/xxxxxx/RGB_1.0_meter/'
       
        rgb_pattern = dir_root+'{}__rgb.png'
        keypoint_mask_pattern_l = dir_root+'keypoint_mask__{}.png'
        road_mask_pattern_l = dir_root+'{}__gt.png'
        overpass_mask_pattern = dir_root + '{}_overpass.png'

        graph_info = dir_root + "{}__gt_pairs_random_sparse" +f"_{config.ROAD_NMS_RADIUS}_{config.NEIGHBOR_RADIUS}_overpass.pkl"

        
        train, val, test = spacenet_dataset_data_partition()


        self.is_train = is_train
        train_split = train 
        test_split = val if is_val else test

        tile_indices = train_split if self.is_train else test_split
        
        self.tile_indices = tile_indices
        
        self.rgbs, self.keypoint_masks_l, self.road_masks_l = [], [], []
        self.keypoint_masks_s, self.road_masks_s = [], []
        self.graph_label_generators = []
        self.graph_points = []
        self.pairs = []
        self.connected = []
        self.overpass_masks = []




        for tile_idx in tile_indices:
            rgb_path = rgb_pattern.format(tile_idx)
            road_mask_path_l = road_mask_pattern_l.format(tile_idx)
            keypoint_mask_path_l = keypoint_mask_pattern_l.format(tile_idx)
            overpass_mask_path = overpass_mask_pattern.format(tile_idx)

            image = read_rgb_img(rgb_path)
            with open(graph_info.format(tile_idx), "rb") as f:
                graph_pair_info = pickle.load(f)
            
            if len(graph_pair_info["points"])==0:
                continue
            
            
            self.rgbs.append(image)
            self.road_masks_l.append(cv2.imread(road_mask_path_l, cv2.IMREAD_GRAYSCALE))
            self.keypoint_masks_l.append(cv2.imread(keypoint_mask_path_l, cv2.IMREAD_GRAYSCALE))
            self.overpass_masks.append(cv2.imread(overpass_mask_path, cv2.IMREAD_GRAYSCALE))

            coord_transform = lambda v : np.stack([v[:, 1], 400 - v[:, 0]], axis=1)

            self.graph_points.append(coord_transform(graph_pair_info["points"]))
            self.pairs.append(graph_pair_info["pairs"][:,0:2])
            self.connected.append(graph_pair_info["pairs"][:,-1])

        print("load the data")
            

        self.sample_min = self.SAMPLE_MARGIN
        self.sample_max = self.IMAGE_SIZE - (self.config.PATCH_SIZE + self.SAMPLE_MARGIN)

        if not self.is_train:
            eval_patches_per_edge = math.ceil((self.IMAGE_SIZE - 2 * self.SAMPLE_MARGIN) / self.config.PATCH_SIZE)
            self.eval_patches = []
            tmp_patch = []
            for i in range(len(tile_indices)):
                tmp_patch += get_patch_info_one_img(i, self.IMAGE_SIZE, self.SAMPLE_MARGIN, self.config.PATCH_SIZE, eval_patches_per_edge)
            
            if config.PATCH_SIZE == 400:
                self.eval_patches = tmp_patch
            else:

                for patch_info in tmp_patch:
                    img_idx = patch_info[0]
                    begin_x, begin_y =  patch_info[1]
                    end_x, end_y = begin_x + self.config.PATCH_SIZE, begin_y + self.config.PATCH_SIZE
                    graph_points = self.graph_points[img_idx]

                    x_coords = graph_points[:, 0]
                    y_coords = graph_points[:, 1]

                    i_indices = np.array(self.pairs[img_idx][:, 0], dtype=int)
                    j_indices =  np.array(self.pairs[img_idx][:,1], dtype=int)


                    valid_mask = (
                        (x_coords[i_indices] >= begin_x) & (x_coords[i_indices] <= end_x) & (y_coords[i_indices] >= begin_y) & (y_coords[i_indices] <= end_y) &
                        (x_coords[j_indices] >= begin_x) & (x_coords[j_indices] <= end_x) & (y_coords[j_indices] >= begin_y) & (y_coords[j_indices] <= end_y)
                    )
                    if sum(valid_mask) > 0:
                        self.eval_patches.append(patch_info)

                        

    def __len__(self):
        if self.is_train:
            return len(self.rgbs) * (1024//self.config.PATCH_SIZE)**2
        else:
            return len(self.eval_patches)
        

    def __getitem__(self, idx):
       
        if self.config.PATCH_SIZE == 400:
            img_idx = np.random.randint(low=0, high=len(self.rgbs))
            rgb_patch = self.rgbs[img_idx]
            keypoint_mask_patch_l = self.keypoint_masks_l[img_idx]
            road_mask_patch_l = self.road_masks_l[img_idx]
            overpass_mask_patch_l = self.overpass_masks[img_idx]

            graph_points = self.graph_points[img_idx]

            pairs = self.pairs[img_idx]
            connected = self.connected[img_idx]



        else:
            if self.is_train:
                img_idx =  np.random.randint(low=0, high=len(self.rgbs))

                init_x,init_y = random.choice(self.graph_points[img_idx])

                begin_x = np.random.randint(low=max(self.sample_min,init_x-self.config.PATCH_SIZE), high=min(self.sample_max+1, init_x+self.config.PATCH_SIZE))
                begin_y = np.random.randint(low=max(self.sample_min,init_y-self.config.PATCH_SIZE), high=min(self.sample_max+1, init_y+self.config.PATCH_SIZE))
                end_x, end_y = begin_x + self.config.PATCH_SIZE, begin_y + self.config.PATCH_SIZE
            else:
                img_idx, (begin_x, begin_y), (end_x, end_y) = self.eval_patches[idx]
            

            rgb_patch = self.rgbs[img_idx][begin_y:end_y, begin_x:end_x, :]
            keypoint_mask_patch_l = self.keypoint_masks_l[img_idx][begin_y:end_y, begin_x:end_x]
            road_mask_patch_l = self.road_masks_l[img_idx][begin_y:end_y, begin_x:end_x]
            overpass_mask_patch_l = self.overpass_masks[img_idx][begin_y:end_y, begin_x:end_x]


            x_coords = self.graph_points[img_idx][:, 0]
            y_coords = self.graph_points[img_idx][:, 1]

            i_indices = np.array(self.pairs[img_idx][:, 0], dtype=int)
            j_indices =  np.array(self.pairs[img_idx][:,1], dtype=int)

            valid_mask = (
                (x_coords[i_indices] >= begin_x) & (x_coords[i_indices] <= end_x) & (y_coords[i_indices] >= begin_y) & (y_coords[i_indices] <= end_y) &
                (x_coords[j_indices] >= begin_x) & (x_coords[j_indices] <= end_x) & (y_coords[j_indices] >= begin_y) & (y_coords[j_indices] <= end_y)
            )

            pairs = self.pairs[img_idx][valid_mask,:]
            connected = self.connected[img_idx][valid_mask]

           
            
            graph_points = self.graph_points[img_idx]
            
        

        rot_index = 0
        if self.is_train:
            rot_index = np.random.randint(0, 4)
            rgb_patch = np.rot90(rgb_patch, rot_index, [0,1]).copy()
            keypoint_mask_patch_l = np.rot90(keypoint_mask_patch_l, rot_index, [0, 1]).copy()
            road_mask_patch_l = np.rot90(road_mask_patch_l, rot_index, [0, 1]).copy()
            overpass_mask_patch_l = np.rot90(overpass_mask_patch_l, rot_index, [0, 1]).copy()

            if self.config.PATCH_SIZE == 400:
                graph_points = rotate_pts(graph_points, 0, 0, rot_index, self.config)
            else:
                graph_points = rotate_pts(graph_points, begin_x, begin_y, rot_index, self.config)
        


        if self.config.PATCH_SIZE != 1024:
            rgb_patch = cv2.resize(rgb_patch, (1024, 1024), interpolation=cv2.INTER_CUBIC)
            keypoint_mask_patch_l = cv2.resize(keypoint_mask_patch_l, (1024, 1024), interpolation=cv2.INTER_NEAREST)
            road_mask_patch_l = cv2.resize(road_mask_patch_l, (1024, 1024), interpolation=cv2.INTER_NEAREST)
            overpass_mask_patch_l = cv2.resize(overpass_mask_patch_l, (1024, 1024), interpolation=cv2.INTER_NEAREST)
            graph_points = graph_points * 1024 / self.config.PATCH_SIZE
        

        


        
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
        line_edges = np.array(line_edges)

        road_mask_l = torch.tensor(road_mask_patch_l, dtype=torch.float32) / 255.0
        road_mask_l = torch.tensor(road_mask_l > 0.5, dtype=torch.float32) 


        return {
            'rgb': torch.tensor(rgb_patch, dtype=torch.float32),
            'keypoint_mask_l': torch.tensor(keypoint_mask_patch_l, dtype=torch.float32) / 255.0,
            'road_mask_l': road_mask_l,
            'overpass_mask_l': torch.tensor(overpass_mask_patch_l, dtype=torch.float32) / 255.0,
            'graph_points': torch.tensor(graph_points, dtype=torch.float32),
            'pairs': torch.tensor(pairs, dtype=torch.int32),
            'line_edges': torch.tensor(line_edges, dtype=torch.int32),
            'connected': torch.tensor(connected, dtype=torch.bool),
            'valid': torch.ones(connected.shape, dtype=torch.bool)
        }


