from rtree import index
import math
import argparse
from tqdm import tqdm
from generate_keypoints import cityscale_data_partition, globalscale_data_partition
import pickle
import math 
import numpy as np 
import scipy.misc 



def apply_adjustment(graph, adjustment):
	current_graph = graph
	counter = 0 
	new_nodes = []

	for k,v in adjustment.items():

		vec = [0,0]

		for vv in v:
			vec[0] += vv[0]
			vec[1] += vv[1]

		vl = vec[0]*vec[0] + vec[1]*vec[1]

		vl = np.sqrt(vl)

		if vl == 0:
			continue

		if vl > 1.0:
			vec[0]/=vl
			vec[1]/=vl

		for l in [1.5,1.0]:

			new_k = (k[0] + (vec[0]*l), k[1] + (vec[1]*l))

			if np.allclose(new_k, k):
				continue

			if new_k not in current_graph:
				new_nodes.append(new_k)

				neighbors = list(current_graph[k])

				del current_graph[k]

				current_graph[new_k] = neighbors

				for nei in neighbors:
					new_nei = []

					for n in current_graph[nei]:
						if n == k:
							new_nei.append(new_k)
							
						else:
							new_nei.append(n)

					current_graph[nei] = new_nei


				counter += 1

				break
			else:
				continue


	print("adjusted ", counter, " nodes")

	return current_graph, counter, new_nodes



def graph_move_node(graph, old_n, new_n):
	nei = list(graph[old_n])
	del graph[old_n]

	graph[new_n] = nei 

	for nn in nei:
		for i in range(len(graph[nn])):
			if graph[nn][i] == old_n:
				graph[nn][i] = new_n

	return graph 


def apply_adjustment_delete_closeby_nodes(graph, adjustment):

	thr = 9.5 
	for k,v in adjustment.items(): 
		if len(v) >= 4: 
			ds = []
			for vv in v:
				ds.append((1.0-distance(vv, (0,0))) * thr)
			sorted(ds)
			gap = sum(ds[0:4])/2.0

			if gap < 12 and len(graph[k]) == 2:
				nei1 = graph[k][0]
				nei2 = graph[k][1]

				del graph[k]
				print("delete a node", k)

				for i in range(len(graph[nei1])):
					if graph[nei1][i] == k:
						graph[nei1][i] = nei2

				for i in range(len(graph[nei2])):
					if graph[nei2][i] == k:
						graph[nei2][i] = nei1

				if nei1 not in adjustment:
					vec = neighbors_norm(graph, k, nei1)
					new_nei1 = (nei1[0] + vec[0] * 5.0, nei1[1] + vec[1] * 5.0)
					graph = graph_move_node(graph, nei1, new_nei1)

				if nei2 not in adjustment:
					vec = neighbors_norm(graph, k, nei2)
					new_nei2 = (nei2[0] + vec[0] * 5.0, nei2[1] + vec[1] * 5.0)
					graph = graph_move_node(graph, nei2, new_nei2)

	return graph 



def neighbors_dist(neighbors, k1, k2):
	a = k1[0] - k2[0]
	b = k1[1] - k2[1]

	return math.sqrt(a*a+b*b)

def neighbors_norm(neighbors, k1, k2):
	l = neighbors_dist(neighbors, k1, k2)
	if l == 0:
		return 0, 0
	a = k1[0] - k2[0]
	b = k1[1] - k2[1]

	return a/l, b/l


def neighbors_cos(neighbors, k1, k2, k3):
	
	vec1 = neighbors_norm(neighbors, k2, k1)
	vec2 = neighbors_norm(neighbors, k3, k1)
	

	return vec1[0] * vec2[0] + vec1[1] * vec2[1]

def ccw(A,B,C):
	return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])

# Return true if line segments AB and CD intersect
def intersect(A,B,C,D):
	return ccw(A,C,D) != ccw(B,C,D) and ccw(A,B,C) != ccw(A,B,D)

def distance(A,B):
	a = A[0]-B[0]
	b = A[1]-B[1]

	return np.sqrt(a*a + b*b)

def intersectPoint(A,B,C,D):
	l = distance(A,B)

	min_d = 100000000000 
	min_p = A

	for i in range(int(l)):
		a = float(i)/l

		x = A[0] * (1-a) + B[0]*a
		y = A[1] * (1-a) + B[1]*a 

		d = distance((x,y),C)
		d += distance((x,y),D)

		if d < min_d:
			min_d = d 
			min_p = (x,y)


	return min_p 


def graph_coverage(nei, p, r = 4):

	visited = {}
	depth = {}
	queue = [p]
	depth[p] = 0
	visited[p] = 1 

	while len(queue)>0:
		cp = queue.pop()

		if depth[cp] > r:
			continue

		for n in nei[cp]:
			if n not in visited:
				depth[n] = depth[cp] + 1 
				queue.append(n)
				visited[n] = 1 

	return visited.keys()



def locate_stacking_road(graph):

	idx = index.Index()

	edges = []
	
	for n1, v in graph.items():
		for n2 in v:
			if (n1,n2) in edges or (n2,n1) in edges:
				continue

			x1 = min(n1[0], n2[0])
			x2 = max(n1[0], n2[0])

			y1 = min(n1[1], n2[1])
			y2 = max(n1[1], n2[1])

			idx.insert(len(edges), (x1,y1,x2,y2))

			edges.append((n1,n2))

	adjustment = {}

	crossing_point = {}


	for edge in edges:
		n1 = edge[0]
		n2 = edge[1]

		x1 = min(n1[0], n2[0])
		x2 = max(n1[0], n2[0])

		y1 = min(n1[1], n2[1])
		y2 = max(n1[1], n2[1])

		candidates = list(idx.intersection((x1,y1,x2,y2)))

		for _candidate in candidates:
			candidate = edges[_candidate]


			if n1 == candidate[0] or n1 == candidate[1] or n2 == candidate[0] or n2 == candidate[1]:
				continue

			if intersect(n1,n2,candidate[0], candidate[1]):

				ip = intersectPoint(n1,n2,candidate[0], candidate[1])

				if (candidate, edge) not in crossing_point:
					crossing_point[(edge, candidate)] = ip

				d = distance(ip, n1)
				thr = 9.5 
				if d < thr:
					vec = neighbors_norm(graph, n1, n2)
					weight = (thr-d)/thr
					vec = (vec[0] * weight, vec[1] * weight)
					
					
					if n1 not in adjustment:
						adjustment[n1] = [vec] 
					else:
						adjustment[n1].append(vec)

				d = distance(ip, n2)
				if d < thr:
					vec = neighbors_norm(graph, n2, n1)
					weight = (thr-d)/thr
					vec = (vec[0] * weight, vec[1] * weight)
					
					
					if n2 not in adjustment:
						adjustment[n2] = [vec] 
					else:
						adjustment[n2].append(vec)


				c1 = candidate[0]
				c2 = candidate[1]


				d = distance(ip, c1)
				if d < thr:
					vec = neighbors_norm(graph, c1, c2)
					weight = (thr-d)/thr
					vec = (vec[0] * weight, vec[1] * weight)
					
					
					if c1 not in adjustment:
						adjustment[c1] = [vec] 
					else:
						adjustment[c1].append(vec)

				d = distance(ip, c2)
				if d < thr:
					vec = neighbors_norm(graph, c2, c1)
					weight = (thr-d)/thr
					vec = (vec[0] * weight, vec[1] * weight)
					
					
					if c2 not in adjustment:
						adjustment[c2] = [vec] 
					else:
						adjustment[c2].append(vec)



	return crossing_point, adjustment

def locate_stacking_road_point(graph):

	idx = index.Index()

	edges = []
	
	for n1, v in graph.items():
		for n2 in v:
			if (n1,n2) in edges or (n2,n1) in edges:
				continue

			x1 = min(n1[0], n2[0])
			x2 = max(n1[0], n2[0])

			y1 = min(n1[1], n2[1])
			y2 = max(n1[1], n2[1])

			idx.insert(len(edges), (x1,y1,x2,y2))

			edges.append((n1,n2))
	points = []



	for edge in edges:
		n1 = edge[0]
		n2 = edge[1]

		x1 = min(n1[0], n2[0])
		x2 = max(n1[0], n2[0])

		y1 = min(n1[1], n2[1])
		y2 = max(n1[1], n2[1])

		candidates = list(idx.intersection((x1,y1,x2,y2)))

		for _candidate in candidates:
			candidate = edges[_candidate]


			if n1 == candidate[0] or n1 == candidate[1] or n2 == candidate[0] or n2 == candidate[1]:
				continue

			if intersect(n1,n2,candidate[0], candidate[1]):
				points.append(n1)
				points.append(n2)
				points.append(candidate[0])
				points.append(candidate[1])

				


	return list(set(points))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test a Segmentation Model')

    parser.add_argument("--dataset", default=None, help="config file (.yml) containing the hyper-parameters for training. ")

    args = parser.parse_args()
	
    if  args.dataset== "cityscale":
	

        IMAGE_SIZE = 2048
        KEYPOINT_RADIUS = 3

        train_list, val_list, test_list = cityscale_data_partition()

        preprocess_list = train_list + val_list + test_list

        dir_root = '/scratch/users/xxxxxx/20cities/'

        for tile in tqdm(preprocess_list):
            gt_graph = pickle.load(open(dir_root + f"region_{tile}_refine_gt_graph.p",'rb'))
            vertices = []
            edges = []
            vertex_flag = True

            