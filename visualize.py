import networkx as nx
import argparse
import math
from tqdm import tqdm
import cv2
import numpy as np
import glob

import os
import numpy as np
import pickle
import networkx as nx
import cv2
import json
import random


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
        # cv2.circle(img, (int(x), int(y)), 4, (0, 255, 255), -1)

    return image

def draw_line_segments_on_image2(image, line_segments, width, color = (15, 160, 253)):
    """
    Draws line segments on a square image using OpenCV.

    Parameters:
    - size: The size of the square image (width and height) in pixels.
    - line_segments: A list of tuples, where each tuple represents a line segment as ((x1, y1), (x2, y2)).
    - width: The width of the lines to be drawn, in pixels.

    Returns:
    - A square image with the given line segments drawn.
    """

    # Create a square image of the given size, initialized to zeros (black)
    # with one channel (grayscale), and dtype uint8
    # image = np.zeros((size, size), dtype=np.uint8)

    # Iterate through the list of line segments
    for segment in line_segments:
        # Unpack the start and end points of the line segment
        (x1, y1), (x2, y2) = segment

        # Draw the line segment on the image
        # The line is drawn with color 255 (white) and the specified width
        cv2.line(image, (x1, y1), (x2, y2), color, width)
        #(15, 160, 253)

    return image

def main(args):
    if args.dataset == 'spacenet':
        IMAGE_SIZE = 400

        dir_root = f'/scratch/users/xxxxxx/RGB_1.0_meter/'
        rgb_pattern = dir_root+'{}__rgb.png'
    elif args.dataset == 'cityscale':
        IMAGE_SIZE = 2048

        dir_root = '/scratch/users/xxxxxx/20cities/'
        rgb_pattern = dir_root + 'region_{}_sat.png'
    elif args.dataset == 'globalscale':
        IMAGE_SIZE = 2048

        dir_root = '/scratch/users/xxxxxx/globalscale/all/'
        rgb_pattern = dir_root + 'region_{}_sat.png'
        if args.out_domain: 
            dir_root = '/scratch/users/xxxxxx/globalscale/all/out_of_domain/'
            rgb_pattern = dir_root + 'region_{}_sat.png'


    fd = args.folder
    os.makedirs(f"/scratch/users/xxxxxx/my_sam_res/{fd}/viz/", exist_ok=True)
    for fn in tqdm(glob.glob(f"/scratch/users/xxxxxx/my_sam_res/{fd}/graph/*__graph.pkl")):
        name = fn.split("/")[-1].split("__")[0]
        gt_graph = pickle.load(open(f"/scratch/users/xxxxxx/my_sam_res/{fd}/graph/{name}__graph.pkl",'rb'))
        pt_tmp = pickle.load(open(f"/scratch/users/xxxxxx/my_sam_res/{fd}/graph/{name}__point.pkl",'rb'))
        pt = []
        for p in pt_tmp:
            pt.append((int(p[0]), int(p[1])))
        # print(pt)

        # Load GT Graph
        graph = nx.Graph()  # undirected
        for n, neis in gt_graph.items():
            for nei in neis:
                graph.add_edge((int(n[0]), int(n[1])), (int(nei[0]), int(nei[1])))

        key_nodes = []
        for node, degree in graph.degree():
            if degree != 2:
                key_nodes.append(node)

        rgb = read_rgb_img(rgb_pattern.format(name))

        RGB_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        draw_line_segments_on_image2(RGB_img, line_segments=graph.edges(), width=3, color = (15, 160, 253))
        draw_points_on_image2(RGB_img, points=pt, radius=4)
        cv2.imwrite(f"/scratch/users/xxxxxx/my_sam_res/{fd}/viz/viz_{name}.png", RGB_img)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test a Segmentation Model')
    parser.add_argument('--folder', type=str, required=True, help='Path to save the result')
    parser.add_argument('--dataset', type=str, required=True, help='Path to the trained model checkpoint')
    parser.add_argument('--out_domain', default=False, action='store_true')

    args = parser.parse_args()
    main(args)