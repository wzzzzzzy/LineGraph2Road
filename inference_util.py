import numpy as np
import scipy
from scipy.spatial import KDTree

import numpy as np
import cv2
from skimage.measure import label, regionprops



def get_points_and_scores_from_mask(mask, threshold):
    rcs = np.column_stack(np.where(mask > threshold))
    xys = rcs[:, ::-1]
    scores = mask[mask > threshold]
    return xys, scores

def nms_keypoints(points, scores, radius):
    sorted_indices = np.argsort(scores)[::-1]
    sorted_points = points[sorted_indices, :]
    kept = np.ones(sorted_indices.shape[0], dtype=bool)
    tree = scipy.spatial.KDTree(sorted_points)
    for idx, p in enumerate(sorted_points):
        if not kept[idx]:
            continue
        neighbor_indices = tree.query_ball_point(p, r=radius)
        kept[neighbor_indices] = False
        kept[idx] = True
    return sorted_points[kept] 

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

def nms_points(points, scores, radius, return_indices=False):
    sorted_indices = np.argsort(scores)[::-1]
    sorted_points = points[sorted_indices, :]
    sorted_scores = scores[sorted_indices]
    kept = np.ones(sorted_indices.shape[0], dtype=bool)
    tree = scipy.spatial.KDTree(sorted_points)
    for idx, p in enumerate(sorted_points):
        if not kept[idx]:
            continue
        neighbor_indices = tree.query_ball_point(p, r=radius)
        neighbor_scores = sorted_scores[neighbor_indices]
        keep_nbr = np.greater(neighbor_scores, 1.0)
        kept[neighbor_indices] = keep_nbr
        kept[idx] = True
    if return_indices:
        return sorted_points[kept], sorted_indices[kept]
    else:
        return sorted_points[kept]

def nms_points_uniform(points, keypoints, scores, radius):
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
        neighbor_indices = tree.query_ball_point(p, r=radius/4)
        kept[neighbor_indices] = False
        kept[idx] = True

    np.random.shuffle(sorted_indices)
    sorted_points = sorted_points[sorted_indices, :]
    kept = kept[sorted_indices]
    tree = scipy.spatial.KDTree(sorted_points)
    for idx, p in enumerate(sorted_points):
        if not kept[idx]:
            continue
        neighbor_indices = tree.query_ball_point(p, r=radius/2)
        kept[neighbor_indices] = False
        kept[idx] = True

    np.random.shuffle(sorted_indices)
    sorted_points = sorted_points[sorted_indices, :]
    kept = kept[sorted_indices]
    tree = scipy.spatial.KDTree(sorted_points)
    for idx, p in enumerate(sorted_points):
        if not kept[idx]:
            continue
        neighbor_indices = tree.query_ball_point(p, r=radius)
        kept[neighbor_indices] = False
        kept[idx] = True

    return sorted_points[kept]
    


def extract_graph_points(keypoint_mask, road_mask, config):
    kp_candidates, kp_scores = get_points_and_scores_from_mask(keypoint_mask, config.ITSC_THRESHOLD * 255)
    kps_0 = nms_keypoints(kp_candidates, kp_scores, config.ITSC_NMS_RADIUS * 1024 / config.PATCH_SIZE )
    kp_candidates, kp_scores = get_points_and_scores_from_mask(road_mask, config.ROAD_THRESHOLD * 255)
    if config.NMS_UNIFORM:
        kps_1= nms_points_uniform(kp_candidates, kps_0, kp_scores, config.ROAD_NMS_RADIUS * 1024 / config.PATCH_SIZE )
    else:
        kps_1= nms_roadpoints(kp_candidates, kps_0, kp_scores, config.ROAD_NMS_RADIUS * 1024 / config.PATCH_SIZE )
    if len(kps_0) and len(kps_1):
        kp_candidates = np.concatenate([kps_0, kps_1], axis=0)
        return kp_candidates
    elif len(kps_0):
        return kps_0
    else:
        return kps_1

def extract_graph_points_overpass(keypoint_mask, road_mask, overpass_mask, config):
    kp_candidates, kp_scores = get_points_and_scores_from_mask(keypoint_mask, config.ITSC_THRESHOLD * 255)
    kps_0 = nms_keypoints(kp_candidates, kp_scores, config.ITSC_NMS_RADIUS * 1024 / config.PATCH_SIZE )
    kp_candidates, kp_scores = get_points_and_scores_from_mask(overpass_mask, config.OVER_THRESHOLD * 255)
    kps_2= nms_roadpoints(kp_candidates, kps_0, kp_scores, config.OVER_NMS_RADIUS * 1024 / config.PATCH_SIZE )

    kp_candidates, kp_scores = get_points_and_scores_from_mask(road_mask, config.ROAD_THRESHOLD * 255)
    if config.NMS_UNIFORM:
        kps_1= nms_points_uniform(kp_candidates, np.concatenate([kps_0, kps_2], axis=0), kp_scores, config.ROAD_NMS_RADIUS * 1024 / config.PATCH_SIZE )
    else:
        kps_1= nms_roadpoints(kp_candidates, np.concatenate([kps_0, kps_2], axis=0), kp_scores, config.ROAD_NMS_RADIUS * 1024 / config.PATCH_SIZE )
    if len(kps_0) and len(kps_2) and len(kps_1):
        kp_candidates = np.concatenate([kps_0, kps_2, kps_1], axis=0)
        return kp_candidates, kps_2
    elif len(kps_0) and len(kps_1):
        kp_candidates = np.concatenate([kps_0, kps_1], axis=0)
        return kp_candidates, kps_2
    elif len(kps_0) and len(kps_2):
        kp_candidates = np.concatenate([kps_0, kps_2], axis=0)
        return kp_candidates, kps_2
    elif len(kps_1) and len(kps_2):
        kp_candidates = np.concatenate([kps_2, kps_2], axis=0)
        return kp_candidates, kps_2
    elif len(kps_0):
        return kps_0, kps_2
    elif len(kps_2):
        return kps_2, kps_2
    else:
        return kps_1, kps_2


def get_pairs_within_distance(points, distance):
    tree = KDTree(points)
    pairs_within_distance = []
    for i, point1 in enumerate(points):
        nearby_points_indices = tree.query_ball_point(point1, distance)
        for idx in nearby_points_indices:
            if i != idx:
                pairs_within_distance.append((i, idx))

    return np.array(points), np.array(pairs_within_distance)


def get_pairs_within_distance_overpass(points, points_overpass, distance):
    tree = KDTree(points)
    pairs_within_distance = []
    for i, point1 in enumerate(points):
        nearby_points_indices = tree.query_ball_point(point1, distance)
        for idx in nearby_points_indices:
            if i != idx:
                pairs_within_distance.append((i, idx))

    return np.array(points), np.array(pairs_within_distance)



def nms_points_sam(points, scores, radius, return_indices=False):
    sorted_indices = np.argsort(scores)[::-1]
    sorted_points = points[sorted_indices, :]
    sorted_scores = scores[sorted_indices]
    kept = np.ones(sorted_indices.shape[0], dtype=bool)
    tree = scipy.spatial.KDTree(sorted_points)
    for idx, p in enumerate(sorted_points):
        if not kept[idx]:
            continue
        neighbor_indices = tree.query_ball_point(p, r=radius)
        neighbor_scores = sorted_scores[neighbor_indices]
        keep_nbr = np.greater(neighbor_scores, 1.0)
        kept[neighbor_indices] = keep_nbr
        kept[idx] = True
    if return_indices:
        return sorted_points[kept], sorted_indices[kept]
    else:
        return sorted_points[kept]

def extract_graph_points_sam(keypoint_mask, road_mask, config):
    kp_candidates, kp_scores = get_points_and_scores_from_mask(keypoint_mask, config.ITSC_THRESHOLD * 255)
    kps_0 = nms_points_sam(kp_candidates, kp_scores, config.ITSC_NMS_RADIUS * 1024 / config.PATCH_SIZE)
    kp_candidates, kp_scores = get_points_and_scores_from_mask(road_mask, config.ROAD_THRESHOLD * 255)
    kps_1 = nms_points_sam(kp_candidates, kp_scores, config.ROAD_NMS_RADIUS * 1024 / config.PATCH_SIZE)
    kp_candidates = np.concatenate([kps_0, kps_1], axis=0)
    kp_scores = np.concatenate([np.ones((kps_0.shape[0])), np.zeros((kps_1.shape[0]))], axis=0)
    kps = nms_points_sam(kp_candidates, kp_scores, config.ROAD_NMS_RADIUS* 1024 / config.PATCH_SIZE)
    return kps