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
import scipy
from generate_keypoints import *
import os
import pyvista
import glob
from generate_overpass import *
import cv2

def read_rgb_img(path):
    bgr = cv2.imread(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb

def draw_points_on_image2(image, points, radius):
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
    # image = np.zeros((size, size), dtype=np.uint8)

    # Iterate through the list of points
    for point in points:
        # Draw each point as a filled circle on the image
        # The circle is drawn with center at 'point', radius as specified, color 255 (white), and filled (thickness=-1)
        cv2.circle(image, point, 4, (0, 255, 255), -1)

    return image


def load_config(path):
    with open(path) as file:
        config_dict = yaml.safe_load(file)
    return Dict(config_dict)

def simplify_graph(gt_graph):
    MG = nx.DiGraph()
    i = 0
    nodes_all = {}
    s2i = {}
    for s in gt_graph:
        s2i[s] = i
        nodes_all[i] = {"x":s[1],"y":s[0]}
        i += 1
    j = 0
    for s in gt_graph:
        for t in gt_graph[s]:
            length = (t[1]-s[1])**2+(t[0]-s[0])**2
            MG.add_edge(s2i[s],s2i[t], length = length, id = j)
            j += 1


    node_attr = {}
    for n in MG.nodes:
        node_attr[n]=nodes_all[n]
    nx.set_node_attributes(MG, node_attr)
    MG_wo = MG.copy()

    for n in MG.nodes:
        if len(list(MG.edges(n))) == 2:
            n0,n1 = MG.nodes[n]["x"], MG.nodes[n]["y"]
            connect = list(MG.adj[n].keys())
            s0,s1 =  MG.nodes[connect[0]]["x"], MG.nodes[connect[0]]["y"]
            t0,t1 =  MG.nodes[connect[1]]["x"], MG.nodes[connect[1]]["y"]

            u = np.array([s0-n0, s1-n1])
            v = np.array([t0-n0, t1-n1])

            dot_product = np.dot(u, v)
    
            magnitude_u = np.linalg.norm(u)
            magnitude_v = np.linalg.norm(v)
            cos_theta = dot_product / (magnitude_u * magnitude_v)

            if abs(cos_theta) < 0.5:
                continue


            u = list(MG.edges(n))[0][1]
            v = list(MG.edges(n))[1][1]
            if (not MG.has_edge(u, v)) and MG.has_edge(u, n) and MG.has_edge(n, v):
                edge0 = MG.edges[u, n]
                edge1 = MG.edges[n, v]
                length = edge0['length']+edge1['length']
                MG.add_edge(u, v, length=length, id=edge0['id'])
                MG.remove_edge(u,n)
                MG.remove_edge(n,v)

            if (not MG.has_edge(v, u)) and MG.has_edge(v, n) and MG.has_edge(n, u):
                edge0 = MG.edges[v, n]
                edge1 = MG.edges[n, u]
                length = edge0['length']+edge1['length']
                MG.add_edge(v, u, length=length, id=edge0['id'])
                MG.remove_edge(v,n)
                MG.remove_edge(n,u)
            

    remove_list = []

    for n in MG.nodes:
        if MG.degree[n]==0:
            remove_list.append(n)

    for n in remove_list:
        MG.remove_node(n)
    
    return MG_wo, MG


def refine_graph(gt_graph, edge_threshold):
    result = defaultdict(list)
    G , G_shrink = simplify_graph(gt_graph)

    e2geom = {}
    finish_edge = []
    keypoints = set()
    for e in G_shrink.edges:
        if e[0] == e[1]:
            continue
        if e in finish_edge:
            continue


        sub_G = G.copy()
        for n in G_shrink.nodes:
            if n not in e:
                sub_G.remove_node(n)
        
        try:
            shortest_path = nx.shortest_path(sub_G, e[0], e[1], weight='length')

        except nx.NetworkXNoPath:
            print("error:", e)
            continue

        coordinates = []

        for n in shortest_path:
            y = G.nodes[n]['y']
            x = G.nodes[n]['x']
            coordinates.append((x,y))

        e2geom[e] = {'geometry': LineString(coordinates).wkt}

        line = LineString(coordinates)


        distances = []

        current_position = 0
        

        while current_position + 2 * edge_threshold -1 < line.length:
            step_size = np.random.uniform(edge_threshold, 2 * edge_threshold-1)
            
            
            
            if current_position + step_size + edge_threshold -1< line.length:
                current_position += step_size
                distances.append(current_position)

        points = [line.interpolate(distance) for distance in distances]
        

        keypoints.add((G.nodes[e[0]]['y'],G.nodes[e[0]]['x']))
        keypoints.add((G.nodes[e[1]]['y'],G.nodes[e[1]]['x']))

        if not points:

            result[(G.nodes[e[0]]['y'],G.nodes[e[0]]['x'])].append((G.nodes[e[1]]['y'],G.nodes[e[1]]['x']))
            result[(G.nodes[e[1]]['y'],G.nodes[e[1]]['x'])].append((G.nodes[e[0]]['y'],G.nodes[e[0]]['x']))
        else:

            result[(G.nodes[e[0]]['y'],G.nodes[e[0]]['x'])].append((int(points[0].y),int(points[0].x)))
            result[(int(points[0].y),int(points[0].x))].append((G.nodes[e[0]]['y'],G.nodes[e[0]]['x']))
            for i in range(len(points)-1):
                result[(int(points[i].y),int(points[i].x))].append((int(points[i+1].y),int(points[i+1].x)))
                result[(int(points[i+1].y),int(points[i+1].x))].append((int(points[i].y),int(points[i].x)))
            result[(G.nodes[e[1]]['y'],G.nodes[e[1]]['x'])].append((int(points[-1].y),int(points[-1].x)))
            result[(int(points[-1].y),int(points[-1].x))].append((G.nodes[e[1]]['y'],G.nodes[e[1]]['x']))

        finish_edge.append(e)
        finish_edge.append((e[1],e[0]))

    return result, keypoints



def euclidean_distance(p1, p2):
    if len(p1)==2:
        return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
    elif len(p1)==3:
        return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2)

def nms_roadpoints(points, keypoints, scores, radius):
    sorted_indices = np.argsort(scores)[::-1]
    sorted_points = points[sorted_indices, :]
    kept = np.ones(sorted_indices.shape[0], dtype=bool)
    tree = scipy.spatial.KDTree(sorted_points)
    for p in keypoints:
        neighbor_indices = tree.query_ball_point(p, r=radius)
        kept[neighbor_indices] = False
    for idx, p in enumerate(sorted_points):
        if not kept[idx]:
            continue
        neighbor_indices = tree.query_ball_point(p, r=radius)
        kept[neighbor_indices] = False
        kept[idx] = True
    return sorted_points[kept]

def sparse_graph(graph, keypoints, distance):
    scores = []
    pts = []

    for k in graph:
        if k not in keypoints:
            pts.append(k)
            scores.append(np.random.uniform(0,0.9))
    if not pts:
        return graph

    kp = nms_roadpoints(np.array(pts), np.array(list(keypoints)), np.array(scores), distance)

    new_graph = graph.copy()

    for k in graph:
        if k not in kp and k not in keypoints :
            if len(new_graph[k])!=2:
                continue
            u,v = new_graph[k]
            new_graph.pop(k)
            new_graph[u].remove(k)
            new_graph[u].append(v)
            new_graph[v].remove(k)
            new_graph[v].append(u)
    return new_graph

    
            
            




def get_pairs_within_distance(graph, distance):
    points = list(graph.keys())
    if len(points)==0:
        return [],[]
    tree = KDTree(points)
    pairs_within_distance = []
    for i, point1 in enumerate(points):
        nearby_points_indices = tree.query_ball_point(point1, distance*1.1)
        for idx in nearby_points_indices:
            point2 = points[idx]
            if point1 != point2:
                dist = euclidean_distance(point1, point2)
                if dist <= distance:
                    is_edge = point2 in graph[point1]
                    pairs_within_distance.append((i, idx, dist, is_edge))
    return points, pairs_within_distance


def get_pairs_within_distance_overpass(graph, distance):
    points = list(graph.keys())
    overpass_points =  locate_stacking_road_point(graph)
    if len(points)==0:
        return [],[]
    pairs_within_distance = []



    tree = KDTree(points)
    
    for i, point1 in enumerate(points):
        nearby_points_indices = tree.query_ball_point(point1, distance*1.1)

        for idx in nearby_points_indices:
            point2 = points[idx]
            if point1 != point2:
                dist = euclidean_distance(point1, point2)
                if dist <= distance:
                    is_edge = point2 in graph[point1]
                    pairs_within_distance.append((i, idx, dist, is_edge))
    if overpass_points:

        overpass_ptree = KDTree(overpass_points)
        
        for i, point1 in enumerate(overpass_points):
            nearby_points_indices = overpass_ptree.query_ball_point(point1, distance*1.1*2)

            for idx in nearby_points_indices:
                point2 = points[idx]
                if point1 != point2:
                    dist = euclidean_distance(point1, point2)
                    if  distance < dist <= 2 * distance:
                        is_edge = point2 in graph[point1]
                        if is_edge:
                            print(i, idx)
                        pairs_within_distance.append((i, idx, dist, is_edge))

    return points, pairs_within_distance



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test a Segmentation Model')

    parser.add_argument("--config", default=None, help="config file (.yml) containing the hyper-parameters for training. ")
    parser.add_argument("--start", default=0, type=int)
    parser.add_argument("--end", default=3338, type=int)
    parser.add_argument('--out_domain', default=False, action='store_true')

    args = parser.parse_args()

    config = load_config(args.config)

    if  config.DATASET == "spacenet":
        IMAGE_SIZE = 400
        KEYPOINT_RADIUS = 3
        with open(f'/scratch/users/xxxxxx/extract_dataset/spacenet_data_split.json','r') as jf:
            data_list = json.load(jf)
        train_list = data_list['train']
        val_list = data_list['validation']
        test_list = data_list['test']

        preprocess_list = train_list + val_list + test_list

        dir_root = f'/scratch/users/xxxxxx/RGB_1.0_meter/'

        for tile in tqdm(preprocess_list):
            gt_graph = pickle.load(open(dir_root + f"{tile}__gt_graph.p",'rb'))
            refined_graph, keypoints = refine_graph(gt_graph, config.ROAD_NMS_RADIUS)

            for p1 in refined_graph:
                for p2 in refined_graph[p1]:
                    if euclidean_distance(p1, p2)>config.NEIGHBOR_RADIUS:
                        print(p1,p2,euclidean_distance(p1, p2) ,"Error")
            refined_graph = sparse_graph(refined_graph, keypoints, config.ROAD_NMS_RADIUS)

            graph = refined_graph

            for it in range(40): 
                cp, adj = locate_stacking_road(graph)
                if it % 5 == 0 and it != 0 :
                    graph = apply_adjustment_delete_closeby_nodes(graph, adj)
                else:
                    graph, c, _ = apply_adjustment(graph, adj)
                    if c == 0:
                        break
            
            refined_graph = graph

            with open(dir_root + f"{tile}__gt_refined_graph_{config.ROAD_NMS_RADIUS}_{config.NEIGHBOR_RADIUS}_overpass.pkl", 'wb') as file:
                pickle.dump(refined_graph, file)
            
            sample_points = []
            pts = locate_stacking_road_point(graph)

            print(len(pts))

            for v in pts:
                sample_points.append((int(v[1]), IMAGE_SIZE-int(v[0])))

            with open(dir_root + f"{tile}_sample_points_{config.ROAD_NMS_RADIUS}_{config.NEIGHBOR_RADIUS}_overpass.pkl", 'wb') as file:
                pickle.dump(sample_points, file)





            keypoint_mask = draw_points_on_image(size=IMAGE_SIZE, points=sample_points, radius=KEYPOINT_RADIUS)

            

            cv2.imwrite(os.path.join(dir_root, f'{tile}_overpass.png'), keypoint_mask)
            

            rgb_pattern = f'/scratch/users/xxxxxx/RGB_1.0_meter/{tile}__rgb.png'
            RGB_img = cv2.cvtColor(read_rgb_img(rgb_pattern), cv2.COLOR_RGB2BGR)

            
            
            keypoint_mask2 = draw_points_on_image2(RGB_img, points=sample_points, radius=KEYPOINT_RADIUS)
            cv2.imwrite(os.path.join(dir_root, f'{tile}_overpass_rgb.png'), keypoint_mask2)


            points, pairs = get_pairs_within_distance(refined_graph, config.NEIGHBOR_RADIUS)
            save_info = {"points": np.array(points), "pairs": np.array(pairs)}
            with open(dir_root + f"{tile}__gt_pairs_random_sparse_{config.ROAD_NMS_RADIUS}_{config.NEIGHBOR_RADIUS}_overpass.pkl", 'wb') as file:
                pickle.dump(save_info, file)
            print(np.array(pairs).shape)
            if len(np.array(pairs).shape)>1:
                print(f"save {tile} for {len(pairs)} pairs, {np.sum(np.array(pairs)[:,-1] if pairs else 0)}.")

    elif  config.DATASET == "cityscale":
        IMAGE_SIZE = 2048
        KEYPOINT_RADIUS = 3

        train_list, val_list, test_list = cityscale_data_partition()


        preprocess_list = train_list + val_list + test_list

        dir_root = '/scratch/users/xxxxxx/20cities/'

        for tile in tqdm(preprocess_list[args.start:args.end]):

            gt_graph = pickle.load(open(dir_root +f"region_{tile}_refine_gt_graph.p",'rb'))
            refined_graph, keypoints = refine_graph(gt_graph, config.ROAD_NMS_RADIUS)

            for p1 in refined_graph:
                for p2 in refined_graph[p1]:
                    if euclidean_distance(p1, p2)>config.NEIGHBOR_RADIUS:
                        print(p1,p2,euclidean_distance(p1, p2) ,"Error")
            refined_graph = sparse_graph(refined_graph, keypoints, config.ROAD_NMS_RADIUS)

            
            
            graph = refined_graph

            for it in range(40):  
                cp, adj = locate_stacking_road(graph)
                if it % 5 == 0 and it != 0 :
                    graph = apply_adjustment_delete_closeby_nodes(graph, adj)
                else:
                    graph, c, _ = apply_adjustment(graph, adj)
                    if c == 0:
                        break
            
            refined_graph = graph

            with open(dir_root + f"{tile}__gt_refined_graph_{config.ROAD_NMS_RADIUS}_{config.NEIGHBOR_RADIUS}_overpass_2.pkl", 'wb') as file:
                pickle.dump(refined_graph, file)
            
            sample_points = []
            pts = locate_stacking_road_point(graph)

            print(len(pts))

            for v in pts:
                sample_points.append((int(v[1]), int(v[0])))

            with open(dir_root + f"{tile}_sample_points_{config.ROAD_NMS_RADIUS}_{config.NEIGHBOR_RADIUS}_overpass_2.pkl", 'wb') as file:
                pickle.dump(sample_points, file)





            keypoint_mask = draw_points_on_image(size=IMAGE_SIZE, points=sample_points, radius=KEYPOINT_RADIUS)

            

            cv2.imwrite(os.path.join(dir_root, f'{tile}_overpass.png'), keypoint_mask)

            rgb_pattern = f'/scratch/users/xxxxxx/20cities/region_{tile}_sat.png'
            RGB_img = cv2.cvtColor(read_rgb_img(rgb_pattern), cv2.COLOR_RGB2BGR)

            
            
            keypoint_mask2 = draw_points_on_image2(RGB_img, points=sample_points, radius=KEYPOINT_RADIUS)
            cv2.imwrite(os.path.join(dir_root, f'{tile}_overpass_rgb.png'), keypoint_mask2)


            points, pairs = get_pairs_within_distance_overpass(refined_graph, config.NEIGHBOR_RADIUS)
            save_info = {"points": np.array(points), "pairs": np.array(pairs)}
            with open(dir_root + f"{tile}__gt_pairs_random_sparse_{config.ROAD_NMS_RADIUS}_{config.NEIGHBOR_RADIUS}_overpass_2.pkl", 'wb') as file:
                pickle.dump(save_info, file)
            print(np.array(pairs).shape)
            if len(np.array(pairs).shape)>1:
                print(f"save {tile} for {len(pairs)} pairs, {np.sum(np.array(pairs)[:,-1] if pairs else 0)}.")

    elif  config.DATASET == "globalscale":
        IMAGE_SIZE = 2048
        KEYPOINT_RADIUS = 3

        train_list, val_list, test_list, test_out_list = globalscale_data_partition()


      
        preprocess_list = train_list + val_list + test_list

        dir_root = '/scratch/users/xxxxxx/globalscale/all/'

        if args.out_domain:
            preprocess_list = test_out_list

            dir_root = '/scratch/users/xxxxxx/globalscale/all/out_of_domain/'

        for tile in tqdm(preprocess_list[args.start:args.end]):

            gt_graph = pickle.load(open(dir_root +f"region_{tile}_refine_gt_graph.p",'rb'))
            refined_graph, keypoints = refine_graph(gt_graph, config.ROAD_NMS_RADIUS)

            refined_graph = sparse_graph(refined_graph, keypoints, config.ROAD_NMS_RADIUS)

            graph = refined_graph

            for it in range(40):  
                cp, adj = locate_stacking_road(graph)
                if it % 5 == 0 and it != 0 :
                    graph = apply_adjustment_delete_closeby_nodes(graph, adj)
                else:
                    graph, c, _ = apply_adjustment(graph, adj)
                    if c == 0:
                        break
            
            refined_graph = graph

            with open(dir_root + f"{tile}__gt_refined_graph_{config.ROAD_NMS_RADIUS}_{config.NEIGHBOR_RADIUS}_overpass_2.pkl", 'wb') as file:
                pickle.dump(refined_graph, file)
            
            sample_points = []
            pts = locate_stacking_road_point(graph)

            print(len(pts))

            for v in pts:
                sample_points.append((int(v[1]), int(v[0])))

            with open(dir_root + f"{tile}_sample_points_{config.ROAD_NMS_RADIUS}_{config.NEIGHBOR_RADIUS}_overpass_2.pkl", 'wb') as file:
                pickle.dump(sample_points, file)





            keypoint_mask = draw_points_on_image(size=IMAGE_SIZE, points=sample_points, radius=KEYPOINT_RADIUS)

            

            cv2.imwrite(os.path.join(dir_root, f'{tile}_overpass.png'), keypoint_mask)

            rgb_pattern = f'/scratch/users/xxxxxx/globalscale/all/region_{tile}_sat.png'
            RGB_img = cv2.cvtColor(read_rgb_img(rgb_pattern), cv2.COLOR_RGB2BGR)

            
            
            keypoint_mask2 = draw_points_on_image2(RGB_img, points=sample_points, radius=KEYPOINT_RADIUS)
            cv2.imwrite(os.path.join(dir_root, f'{tile}_overpass_rgb.png'), keypoint_mask2)
            


            points, pairs = get_pairs_within_distance_overpass(refined_graph, config.NEIGHBOR_RADIUS)
            save_info = {"points": np.array(points), "pairs": np.array(pairs)}
            with open(dir_root + f"{tile}__gt_pairs_random_sparse_{config.ROAD_NMS_RADIUS}_{config.NEIGHBOR_RADIUS}_overpass_2.pkl", 'wb') as file:
                pickle.dump(save_info, file)
            if len(np.array(pairs).shape)>1:
                print(f"save {tile} for {len(pairs)} pairs, {np.sum(np.array(pairs)[:,-1] if pairs else 0)}.")

