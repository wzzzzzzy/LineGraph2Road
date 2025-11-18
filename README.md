
# LineGraph2Road: Structural Graph Reasoning on Line Graphs for Road Network Extraction


This repository is the official implementation of [LineGraph2Road: Structural Graph Reasoning on Line Graphs for Road Network Extraction](). 

![Caption or Alt Text](framework.png)

## Requirements

To install requirements:

```setup
pip install -r requirements.txt
```

>📋  Describe how to set up the environment, e.g. pip/conda/docker commands, download datasets, etc...

## Download data

[SpaceNet](https://github.com/TonyXuQAQ/RNGDetPlusPlus/blob/master/spacenet/prepare_dataset/preprocessing.bash)

[City-scale](https://github.com/TonyXuQAQ/RNGDetPlusPlus/blob/master/cityscale/prepare_dataset/preprocessing.bash)

[Global-scale](https://github.com/earth-insights/samroadplus)

Download the SAM ViT-B [checkpoint](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth)
change the SAM_CKPT_PATH in config file to the path you save it.
## Preprocessing

To preprocess the data:

```generate keypoint mask
python3 generate_keypoints.py --dataset DATASET_NAME
```
DATASET_NAME can be chosen from ["vessel", "spacenet", "cityscale", "globalscale"].

```generate road mask
python3 generate_seg_mask.py --dataset DATASET_NAME
```
DATASET_NAME can be chosen from ["cityscale", "globalscale"].

```generate candidate edges
python3 generate_pairs.py --config ../config/DATASET_NAME.yaml
```
DATASET_NAME can be chosen from ["vessel", "spacenet", "cityscale", "globalscale"].



## Training

To train the model in the paper, run this command:

```train
 python3 train.py --config config/DATASET_NAME.yaml --name=PROJECT_NAME
 ```

DATASET_NAME can be chosen from ["spacenet", "cityscale", "globalscale"].


## Evaluation

To evaluate my model on ImageNet, run:

```eval
python3 inference.py  --config config/DATASET_NAME.yaml --model_path MODEL_PATH
```
DATASET_NAME can be chosen from ["spacenet", "cityscale", "globalscale"].
MODEL_PATH is the path you save your checkpoint


See RNGDet++ Repo for APLS and TOPO evaluation for [SpaceNet](https://github.com/TonyXuQAQ/RNGDetPlusPlus/tree/master/spacenet/metrics) and [City-scale, Global-scale](https://github.com/TonyXuQAQ/RNGDetPlusPlus/tree/master/cityscale/metrics)

## Pre-trained Models

You can download pretrained models here:

[SpaceNet]()
[City-scale]()
[Global-scale]()


## Results

Our model achieves the following performance on :

| Methods                        | Prec.↑ | Rec.↑  | F1↑   | APLS↑ | Prec.↑ | Rec.↑  | F1↑   | APLS↑ |
|--------------------------------|--------|--------|-------|--------|--------|--------|-------|--------|
|                                | **City-scale Dataset**             |        |       |        | **SpaceNet Dataset**              |        |       |        |
|  [RoadTracer]()               | 78.00  | 57.44  | 66.16 | 57.29  | 78.61  | 62.45  | 69.90 | 56.03  |
|  [Sat2Graph](https://github.com/songtaohe/Sat2Graph)                 | 80.70  | 72.28  | 76.26 | 63.14  | 85.93  | 76.55  | 80.97 | 64.43  |
|  [TD-Road](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136690553.pdf)                   | 81.94  | 71.63  | 76.43 | 65.74  | 84.81  | **77.80**  | 81.15 | 65.15  |
|  [RNGDet](https://github.com/TonyXuQAQ/RNGDetPlusPlus)                    | 85.97  | 69.78  | 76.87 | 65.75  | 90.91  | 73.25  | 81.13 | 65.61  |
|  [RNGDet++](https://github.com/TonyXuQAQ/RNGDetPlusPlus)                  | 85.65  | 72.58  | 78.44 | 67.76  | 91.34  | 75.24  | 82.51 | 67.73  |
|  [SAM-Road](https://github.com/htcr/sam_road)                  | 90.47  | 67.69  | 77.23 | 68.37  | 93.03  | 70.97  | 80.52 | 71.64  |
|  [SAM-Road++](https://github.com/earth-insights/samroadplus)                | 88.39  | 73.39  | 80.01 | 68.34  | **93.68**  | 72.23  | 81.57 | 73.44  |
| **Ours**                      | 91.09  | 75.44  | 82.37 | 68.88  | 92.82  | 77.11  | **84.24** | **73.94** |
| **Ours** w/ Overpass          | **93.28*  | **75.45**  | **82.37** | **70.85**  | 93.50  | 76.38  | 84.08 | 73.36 |

# NOTICE
This project is based on [Segment Anything](https://github.com/facebookresearch/segment-anything)

# Acknowledgement

We sincerely appreciate the authors of the following codebases which made this project possible:

[Segment Anything](https://github.com/facebookresearch/segment-anything)

[RNGDet++](https://github.com/TonyXuQAQ/RNGDetPlusPlus)

[Sat2Graph](https://github.com/songtaohe/Sat2Graph)

[SAM-Road](https://github.com/htcr/sam_road)