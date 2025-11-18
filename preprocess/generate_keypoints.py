import pickle
import argparse
import json
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import Point, LineString
from collections import defaultdict
from tqdm import tqdm
import math
from scipy.spatial import KDTree
import yaml
from addict import Dict
import cv2
import os
import glob
import pyvista

def cityscale_data_partition():
     # dataset partition
    indrange_train = []
    indrange_test = []
    indrange_validation = []

    for x in range(180):
        if x % 10 < 8 :
            indrange_train.append(x)

        if x % 10 == 9:
            indrange_test.append(x)

        if x % 20 == 18:
            indrange_validation.append(x)

        if x % 20 == 8:
            indrange_test.append(x)
    return indrange_train, indrange_validation, indrange_test


def globalscale_data_partition():
    # dataset partition
    indrange_train = []
    indrange_test = []
    indrange_test_out_domain = []
    indrange_validation = []
    #0-2374 train
    #2375-2713 val
    #2714-3337 indomain
    for x in range(2375):
        indrange_train.append(x)
    
    for x in range(2375,2714):
        indrange_validation.append(x)

    for x in range(2714,3338):
        indrange_test.append(x)
    
    for x in range(130):
        indrange_test_out_domain.append(x)
    return indrange_train, indrange_validation, indrange_test,indrange_test_out_domain


def draw_points_on_image(size, points, radius):
    """
    Draws points on a square image using OpenCV.

    Parameters:
    - size: The size of the square image (width and height) in pixels.
    - points: A list of tuples, where each tuple represents the (x, y) coordinates of a point in pixel coordinates.
    - radius: The radius of the circles to be drawn for each point, in pixels.

    Returns:
    - A square image with the given points drawn as filled circles.
    """

    # Create a square image of the given size, initialized to zeros (black), with one channel (grayscale), and dtype uint8
    image = np.zeros((size, size), dtype=np.uint8)

    # Iterate through the list of points
    for point in points:
        # Draw each point as a filled circle on the image
        # The circle is drawn with center at 'point', radius as specified, color 255 (white), and filled (thickness=-1)
        cv2.circle(image, point, radius, 255, -1)

    return image

def create_interpolated_volume(shape, keypoints, sigma=1.0):
    volume = np.zeros(shape, dtype=np.float32)

    for keypoint in keypoints:
        z, y, x = keypoint
        grid = np.indices(shape)  
        distances = (grid[0] - z)**2 + (grid[1] - y)**2 + (grid[2] - x)**2  
        gaussian = np.exp(-distances / (2 * sigma**2))
        volume += gaussian
    volume = np.clip(volume, 0, 1)
    return volume


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test a Segmentation Model')
    parser.add_argument("--dataset", choices=["vessel", "spacenet", "cityscale", "globalscale"], default=None, help="dataset name")

    args = parser.parse_args()



    if  args.dataset == "spacenet":
        IMAGE_SIZE = 400
        KEYPOINT_RADIUS = 3
        with open(f'/scratch/users/xxxxx/extract_dataset/spacenet_data_split.json','r') as jf:
            data_list = json.load(jf)
        train_list = data_list['train']
        val_list = data_list['validation']
        test_list = data_list['test']

        preprocess_list = train_list + val_list + test_list

        dir_root = f'/scratch/users/xxxxx/RGB_1.0_meter/'

        for tile in tqdm(preprocess_list):
            gt_graph = pickle.load(open(dir_root + f"{tile}__gt_graph.p",'rb'))
            vertices = []
            edges = []
            vertex_flag = True

            graph_l = nx.Graph()  # undirected
            for n, neis in gt_graph.items():
                for nei in neis:
                    graph_l.add_edge((int(n[1]), IMAGE_SIZE-int(n[0])), (int(nei[1]), IMAGE_SIZE-int(nei[0])))

            # degree != 2
            key_nodes_l = []
            for node, degree in graph_l.degree():
                if degree != 2:
                    key_nodes_l.append(node)
                else:
                    n0,n1 = node
                    connect = list(graph_l.adj[node].keys())
                    s0,s1 =  connect[0]
                    t0,t1 =  connect[1]

                    u = np.array([s0-n0, s1-n1])
                    v = np.array([t0-n0, t1-n1])
                    dot_product = np.dot(u, v)
                    magnitude_u = np.linalg.norm(u)
                    magnitude_v = np.linalg.norm(v)
                    
                    cos_theta = dot_product / (magnitude_u * magnitude_v)

                    if abs(cos_theta) < 0.5:
                        key_nodes_l.append(node)

            keypoint_mask = draw_points_on_image(size=IMAGE_SIZE, points=key_nodes_l, radius=KEYPOINT_RADIUS)
            cv2.imwrite(os.path.join(dir_root, f'keypoint_mask__{tile}.png'), keypoint_mask)
            

    elif  args.dataset== "cityscale":
        
        IMAGE_SIZE = 2048
        KEYPOINT_RADIUS = 3
        train_list, val_list, test_list = cityscale_data_partition()
        preprocess_list = train_list + val_list + test_list
        dir_root = '/scratch/users/xxxxx/20cities/'
        for tile in tqdm(preprocess_list):
            gt_graph = pickle.load(open(dir_root + f"region_{tile}_refine_gt_graph.p",'rb'))
            vertices = []
            edges = []
            vertex_flag = True

            graph_l = nx.Graph()  
            for n, neis in gt_graph.items():
                for nei in neis:
                    graph_l.add_edge((int(n[1]), int(n[0])), (int(nei[1]), int(nei[0])))

            key_nodes_l = []
            for node, degree in graph_l.degree():
                if degree != 2:
                    key_nodes_l.append(node)
                else:
                    n0,n1 = node
                    connect = list(graph_l.adj[node].keys())
                    s0,s1 =  connect[0]
                    t0,t1 =  connect[1]

                    u = np.array([s0-n0, s1-n1])
                    v = np.array([t0-n0, t1-n1])
                    dot_product = np.dot(u, v)
                    magnitude_u = np.linalg.norm(u)
                    magnitude_v = np.linalg.norm(v)
                    cos_theta = dot_product / (magnitude_u * magnitude_v)

                    if abs(cos_theta) < 0.5:
                        key_nodes_l.append(node)

            keypoint_mask = draw_points_on_image(size=IMAGE_SIZE, points=key_nodes_l, radius=KEYPOINT_RADIUS)
            cv2.imwrite(os.path.join(dir_root, f'region_{tile}_keypoint_mask.png'), keypoint_mask)
            

    elif  args.dataset== "globalscale":
        IMAGE_SIZE = 2048
        KEYPOINT_RADIUS = 3
        train_list, val_list, test_list, test_out = globalscale_data_partition()
        preprocess_list = train_list + val_list + test_list
        dir_root = '/scratch/users/xxxxx/globalscale/all/'

        for tile in tqdm(preprocess_list):
            gt_graph = pickle.load(open(dir_root + f"region_{tile}_refine_gt_graph.p",'rb'))
            vertices = []
            edges = []
            vertex_flag = True

            graph_l = nx.Graph()  
            for n, neis in gt_graph.items():
                for nei in neis:
                    graph_l.add_edge((int(n[1]), int(n[0])), (int(nei[1]), int(nei[0])))

            key_nodes_l = []
            for node, degree in graph_l.degree():
                if degree != 2:
                    key_nodes_l.append(node)
                else:
                    n0,n1 = node
                    connect = list(graph_l.adj[node].keys())
                    if len(connect)!=2:
                        continue
                    s0,s1 =  connect[0]
                    t0,t1 =  connect[1]
                    u = np.array([s0-n0, s1-n1])
                    v = np.array([t0-n0, t1-n1])
                    dot_product = np.dot(u, v)
                    magnitude_u = np.linalg.norm(u)
                    magnitude_v = np.linalg.norm(v)
                    cos_theta = dot_product / (magnitude_u * magnitude_v)
                    if abs(cos_theta) < 0.5:
                        key_nodes_l.append(node)

            keypoint_mask = draw_points_on_image(size=IMAGE_SIZE, points=key_nodes_l, radius=KEYPOINT_RADIUS)
            cv2.imwrite(os.path.join(dir_root, f'region_{tile}_keypoint_mask.png'), keypoint_mask)
            







        