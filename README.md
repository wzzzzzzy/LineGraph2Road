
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

Download pretrained models from [Hugging Face](https://huggingface.co/wzzzzzzy-99/LineGraph2Road/tree/main):

| Dataset | Standard | With overpass head |
| --- | --- | --- |
| SpaceNet | [Download](https://huggingface.co/wzzzzzzy-99/LineGraph2Road/resolve/main/spacenet_sam_0416_new_edge4_nooffset_newpairs_nei64_model-9.pth?download=true) | [Download](https://huggingface.co/wzzzzzzy-99/LineGraph2Road/resolve/main/spacenet_sam_1106_nei64_overpass_0_model-9.pth?download=true) |
| City-scale | [Download](https://huggingface.co/wzzzzzzy-99/LineGraph2Road/resolve/main/cityscale_sam_0413_nei64_512_2500_model-9.pth?download=true) | [Download](https://huggingface.co/wzzzzzzy-99/LineGraph2Road/resolve/main/cityscale_sam_0221_nei64_512_overpass_model-9.pth?download=true) |
| Global-scale | — | [Download](https://huggingface.co/wzzzzzzy-99/LineGraph2Road/resolve/main/globalscale_sam_0923_nei64_512_overpass_model-29.pth?download=true) |

See the [model card](https://huggingface.co/wzzzzzzy-99/LineGraph2Road) for checkpoint details and historical evaluation notes.



# NOTICE
This project is based on [Segment Anything](https://github.com/facebookresearch/segment-anything)

# Acknowledgement

We sincerely appreciate the authors of the following codebases which made this project possible:

[Segment Anything](https://github.com/facebookresearch/segment-anything)

[RNGDet++](https://github.com/TonyXuQAQ/RNGDetPlusPlus)

[Sat2Graph](https://github.com/songtaohe/Sat2Graph)

[SAM-Road](https://github.com/htcr/sam_road)