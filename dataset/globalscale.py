import torch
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
from scipy.spatial import KDTree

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

def globalscale_data_partition():
    indrange_train = []
    indrange_test = []
    indrange_test_out_domain = []
    indrange_validation = []

    for x in range(2375):
        indrange_train.append(x)
    
    for x in range(2375,2714):
        indrange_validation.append(x)

    for x in range(2714,3338):
        indrange_test.append(x)
    
    for x in range(130):
        indrange_test_out_domain.append(x)
    return indrange_train, indrange_validation, indrange_test,indrange_test_out_domain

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

def euclidean_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

def points_in_box(points, x_min, y_min, x_max, y_max):
    points = np.array(points) 
    inside_x = (points[:, 0] >= x_min) & (points[:, 0] <= x_max)
    inside_y = (points[:, 1] >= y_min) & (points[:, 1] <= y_max)
    inside_points = points[inside_x & inside_y]
    inside_points = [tuple(row) for row in inside_points]

    return inside_points

def get_pairs_within_distance(graph, distance, x0=0, y0=0, config = None):
    if len(list(graph.keys()))==0:
        return [],[]
    points = points_in_box(list(graph.keys()), x0, y0, x0 + config.PATCH_SIZE, y0 + config.PATCH_SIZE)
    
    if len(points)==0:
        return [],[]
    tree = KDTree(points)
    pairs_within_distance = []
    for i, point1 in enumerate(points):
        nearby_points_indices = tree.query_ball_point(point1, distance*1.1)

        if len(nearby_points_indices) > 16:
            distances = []
            for idx in nearby_points_indices:
                point2 = points[idx]
                if point1 != point2:
                    dist = euclidean_distance(point1, point2)
                    distances.append((idx, dist))
            sorted_nearby_points_indices = sorted(distances, key=lambda item: item[1])
            nearby_points_indices = [idx for idx, _ in sorted_nearby_points_indices[:16]]

        for idx in nearby_points_indices:
            point2 = points[idx]
            if point1 != point2:
                dist = euclidean_distance(point1, point2)
                if dist <= distance:
                    is_edge = point2 in graph[point1]
                    pairs_within_distance.append((i, idx, dist, is_edge))

    return np.array(points), np.array(pairs_within_distance)

def draw_points_on_image(image, points, radius):
    for point in points:
        cv2.circle(image, point, radius, (0, 255, 255), -1)
    return image

class GlobalScaleDataset(Dataset):
    def __init__(self, config, is_train, transform=None, is_val = False, subpart = False, out_domain=False):

        self.transform = transform
        self.config = config


        self.IMAGE_SIZE = 2048
        self.SAMPLE_MARGIN = 64
        dir_root = '/scratch/users/xxxxxx/globalscale/all/'
        
        if out_domain:
            dir_root = '/scratch/users/xxxxxx/globalscale/all/out_of_domain/'

        rgb_pattern = dir_root + 'region_{}_sat.png'
        keypoint_mask_pattern = dir_root + 'region_{}_keypoint_mask.png'
        road_mask_pattern = dir_root + 'region_{}_road_mask.png'
        overpass_mask_pattern = dir_root + '{}_overpass.png'

        refined_graph_pattern = dir_root + "{}__gt_refined_graph_" + f"{config.ROAD_NMS_RADIUS}_{config.NEIGHBOR_RADIUS}_overpass_2.pkl"
        graph_info = dir_root + "{}__gt_pairs_random_sparse_"+f"{config.ROAD_NMS_RADIUS}_{config.NEIGHBOR_RADIUS}_overpass_2.pkl"
        


            
        train, val, test, test_out = globalscale_data_partition()


        self.is_train = is_train

        train_split = train 



        test_split = val if is_val else test
        if out_domain and not is_val:
            test_split = test_out

        if subpart:
            sample_ratio = 1/32
            if out_domain:
                sample_ratio = 1/8
            n = len(test_split)
            sample_size = int(n * sample_ratio)

            indices = np.linspace(0, n - 1, sample_size, dtype=int)
            test_split = [test_split[i] for i in indices]

        tile_indices = train_split if self.is_train else test_split
        
        self.tile_indices = tile_indices

        coord_transform = lambda v : v[:, ::-1]
        
        self.rgbs, self.keypoint_masks, self.road_masks = [], [], []
        self.graph_label_generators = []
        self.graph_points = []
        self.pairs = []
        self.connected = []
        self.refined_graph = []
        self.rgb_patterns = []
        self.overpass_masks = []



        i = -1
        for tile_idx in tile_indices:
            i += 1
            rgb_path = rgb_pattern.format(tile_idx)
            road_mask_path = road_mask_pattern.format(tile_idx)
            keypoint_mask_path = keypoint_mask_pattern.format(tile_idx)
            overpass_mask_path = overpass_mask_pattern.format(tile_idx)


            image = read_rgb_img(rgb_path)
            with open(refined_graph_pattern.format(tile_idx), "rb") as f:
                refined_graph = pickle.load(f)
            

            if len(list(refined_graph.keys()))==0:
                continue
            
            transformed_refined_graph = {}
            for v in refined_graph:
                transformed_refined_graph[(v[1],v[0])] = []
                for u in refined_graph[v]:
                    transformed_refined_graph[(v[1],v[0])].append((u[1],u[0]))
            with open(graph_info.format(tile_idx), "rb") as f:
                graph_pair_info = pickle.load(f)
            
            self.rgbs.append(image)

            self.road_masks.append(cv2.imread(road_mask_path, cv2.IMREAD_GRAYSCALE))
            self.keypoint_masks.append(cv2.imread(keypoint_mask_path, cv2.IMREAD_GRAYSCALE))
            self.overpass_masks.append(cv2.imread(overpass_mask_path, cv2.IMREAD_GRAYSCALE))

            if self.config.PATCH_SIZE != 1024:
                self.refined_graph.append(transformed_refined_graph)
            self.graph_points.append(coord_transform(graph_pair_info["points"]))
            self.pairs.append(graph_pair_info["pairs"][:,0:2])
            self.connected.append(graph_pair_info["pairs"][:,-1])

            self.rgb_patterns.append(i)
        print("load the data")
            

        self.sample_min = self.SAMPLE_MARGIN
        self.sample_max = self.IMAGE_SIZE - (self.config.PATCH_SIZE + self.SAMPLE_MARGIN)

        if not self.is_train:
            eval_patches_per_edge = math.ceil((self.IMAGE_SIZE - 2 * self.SAMPLE_MARGIN) / self.config.PATCH_SIZE)
            self.eval_patches = []
            tmp_patch = []
            for i in range(len(self.rgbs)):
                tmp_patch += get_patch_info_one_img(i, self.IMAGE_SIZE, self.SAMPLE_MARGIN, self.config.PATCH_SIZE, eval_patches_per_edge)
            
            if config.PATCH_SIZE == config.IMAGE_SIZE:
                self.eval_patches = tmp_patch
            else:
                for patch_info in tmp_patch:
                    img_idx = patch_info[0]
                    begin_x, begin_y =  patch_info[1]
                    _, pairs_within_distance = get_pairs_within_distance(self.refined_graph[img_idx], self.config.NEIGHBOR_RADIUS, x0=begin_x, y0=begin_y, config = self.config)
                    if len(pairs_within_distance) > 1:
                        self.eval_patches.append(patch_info)

        

    def __len__(self):
        if self.is_train:
            return len(self.rgbs) * (self.IMAGE_SIZE//self.config.PATCH_SIZE)**2
        else:
            return len(self.eval_patches)
        

    def __getitem__(self, idx):
       
        if self.config.PATCH_SIZE == self.IMAGE_SIZE:
            img_idx = idx
            rgb_patch = self.rgbs[img_idx]
            keypoint_mask_patch_l = self.keypoint_masks[img_idx]
            road_mask_patch_l = self.road_masks[img_idx]
            overpass_mask_patch_l = self.overpass_masks[img_idx]
            


            graph_points = self.graph_points[img_idx]
            rgb_pattern = self.rgb_patterns[img_idx]

            pairs = self.pairs[img_idx]
            connected = self.connected[img_idx]
            

        else:
            if self.is_train:
                img_idx =  np.random.randint(low=0, high=len(self.rgbs))
                init_x,init_y = random.choice(list(self.refined_graph[img_idx].keys()))
                while init_x < self.SAMPLE_MARGIN or init_x >= self.IMAGE_SIZE - self.SAMPLE_MARGIN or \
                    init_y < self.SAMPLE_MARGIN or init_y >= self.IMAGE_SIZE - self.SAMPLE_MARGIN:
                    init_x,init_y = random.choice(list(self.refined_graph[img_idx].keys()))

                begin_x = np.random.randint(low=max(self.sample_min,init_x-self.config.PATCH_SIZE), high=min(self.sample_max+1, init_x+self.config.PATCH_SIZE))
                begin_y = np.random.randint(low=max(self.sample_min,init_y-self.config.PATCH_SIZE), high=min(self.sample_max+1, init_y+self.config.PATCH_SIZE))
                end_x, end_y = begin_x + self.config.PATCH_SIZE, begin_y + self.config.PATCH_SIZE
            else:
                img_idx, (begin_x, begin_y), (end_x, end_y) = self.eval_patches[idx]
            
            graph_points, pairs_within_distance = get_pairs_within_distance(self.refined_graph[img_idx], self.config.NEIGHBOR_RADIUS, x0=begin_x, y0=begin_y, config = self.config)
            
            while self.is_train and len(pairs_within_distance)==0:
                img_idx =  np.random.randint(low=0, high=len(self.rgbs))
                init_x,init_y = random.choice(list(self.refined_graph[img_idx].keys()))
                while init_x < self.SAMPLE_MARGIN or init_x >= self.IMAGE_SIZE - self.SAMPLE_MARGIN or \
                    init_y < self.SAMPLE_MARGIN or init_y >= self.IMAGE_SIZE - self.SAMPLE_MARGIN:
                    init_x,init_y = random.choice(list(self.refined_graph[img_idx].keys()))
                begin_x = np.random.randint(low=max(self.sample_min,init_x-self.config.PATCH_SIZE), high=min(self.sample_max+1, init_x+self.config.PATCH_SIZE))
                
                begin_y = np.random.randint(low=max(self.sample_min,init_y-self.config.PATCH_SIZE), high=min(self.sample_max+1, init_y+self.config.PATCH_SIZE))
                end_x, end_y = begin_x + self.config.PATCH_SIZE, begin_y + self.config.PATCH_SIZE
                graph_points, pairs_within_distance = get_pairs_within_distance(self.refined_graph[img_idx], self.config.NEIGHBOR_RADIUS, x0=begin_x, y0=begin_y, config = self.config)

            rgb_patch = self.rgbs[img_idx][begin_y:end_y, begin_x:end_x, :]
            keypoint_mask_patch_l = self.keypoint_masks[img_idx][begin_y:end_y, begin_x:end_x]
            road_mask_patch_l = self.road_masks[img_idx][begin_y:end_y, begin_x:end_x]
            overpass_mask_patch_l = self.overpass_masks[img_idx][begin_y:end_y, begin_x:end_x]

            rgb_pattern = self.rgb_patterns[img_idx]

            
            pairs = pairs_within_distance[:,0:2]
            connected = pairs_within_distance[:,-1]
            
            
            



        rot_index = 0
        if self.is_train:
            rot_index = np.random.randint(0, 4)
            rgb_patch = np.rot90(rgb_patch, rot_index, [0,1]).copy()
            keypoint_mask_patch_l = np.rot90(keypoint_mask_patch_l, rot_index, [0, 1]).copy()
            road_mask_patch_l = np.rot90(road_mask_patch_l, rot_index, [0, 1]).copy()
            overpass_mask_patch_l = np.rot90(overpass_mask_patch_l, rot_index, [0, 1]).copy()


            if self.config.PATCH_SIZE == self.IMAGE_SIZE:
                graph_points = rotate_pts(graph_points, 0, 0, rot_index, self.config)
            else:
                graph_points = rotate_pts(graph_points, begin_x, begin_y, rot_index, self.config)
        else:
            graph_points -= np.array([begin_x, begin_y])
        


        if self.config.PATCH_SIZE != 1024:
            rgb_patch = cv2.resize(rgb_patch, (1024, 1024), interpolation=cv2.INTER_CUBIC)
            keypoint_mask_patch_l = cv2.resize(keypoint_mask_patch_l, (1024, 1024), interpolation=cv2.INTER_NEAREST)
            road_mask_patch_l = cv2.resize(road_mask_patch_l, (1024, 1024), interpolation=cv2.INTER_NEAREST)
            overpass_mask_patch_l = cv2.resize(overpass_mask_patch_l, (1024, 1024), interpolation=cv2.INTER_NEAREST)
            graph_points = graph_points * 1024 / self.config.PATCH_SIZE
        
        graph_points= np.clip(graph_points, 0, 1024)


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


        return {
            'rgb': torch.tensor(rgb_patch, dtype=torch.float32),
            'keypoint_mask_l': torch.tensor(keypoint_mask_patch_l, dtype=torch.float32) / 255.0,
            'road_mask_l': torch.tensor(road_mask_patch_l, dtype=torch.float32) / 255.0,
            'overpass_mask_l': torch.tensor(overpass_mask_patch_l, dtype=torch.float32) / 255.0,
            'graph_points': torch.tensor(graph_points, dtype=torch.float32),
            'pairs': torch.tensor(pairs, dtype=torch.int32),
            'line_edges': torch.tensor(line_edges, dtype=torch.int32),
            'connected': torch.tensor(connected, dtype=torch.bool),
            'valid': torch.ones(connected.shape, dtype=torch.bool),
            'rgb_pattern': torch.tensor(rgb_pattern, dtype=torch.int32)
        }


