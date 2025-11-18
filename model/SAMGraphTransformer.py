import torch
import torch.nn as nn
import torch.nn.functional as F

import torchvision.models.segmentation as segmentation
from functools import partial
from .image_encoder import ImageEncoderViT
from .mask_decoder import MaskDecoder
from .prompt_encoder import PromptEncoder
from .common import LayerNorm2d, MLPBlock
from .transformer import TwoWayTransformer
from .efficient_encoder import ImageEncoderViT as EfficientImageEncoderViT
import pprint
from torchvision.ops import RoIAlign, RoIPool

from torch_geometric.nn import TransformerConv, GPSConv, GINConv
import math




class EdgeGraphTransformerEncoderLayer(nn.Module):
    def __init__(self, hidden_dim, heads, dim_feedforward, dropout=0.1):
        super(EdgeGraphTransformerEncoderLayer, self).__init__()

        self.hidden_dim = hidden_dim
        self.heads =  heads
        
        self.self_attention = TransformerConv(self.hidden_dim, self.hidden_dim//heads, heads=heads, root_weight = False, dropout = dropout)
        
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_dim, dim_feedforward),
            nn.ReLU(),
            nn.Linear(dim_feedforward, hidden_dim)
        )
        
        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, node_embeddings, line_edge_index, edge_attr):

        src = node_embeddings
        attention_output = self.self_attention(x = node_embeddings, edge_index=line_edge_index, edge_attr=edge_attr)
        src = src + self.dropout(attention_output) 
        src = self.layer_norm1(src)  
        
        ff_output = self.feedforward(src)
        src = src + self.dropout(ff_output) 
        src = self.layer_norm2(src) 
        
        return src



class EdgeGraphMLPEncoderLayer(nn.Module):
    def __init__(self, hidden_dim, heads, dim_feedforward, dropout=0.1):
        super(EdgeGraphMLPEncoderLayer, self).__init__()

        self.hidden_dim = hidden_dim
        self.heads =  heads
        
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_dim, dim_feedforward),
            nn.ReLU(),
            nn.Linear(dim_feedforward, hidden_dim)
        )
        
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, node_embeddings):
        src = node_embeddings
        
        ff_output = self.feedforward(src)
        src = src + self.dropout(ff_output)  
        src = self.layer_norm2(src)  
        
        return src




class EdgeGraphTransformerPreNLEncoderLayer(nn.Module):
    def __init__(self, hidden_dim, heads, dim_feedforward, dropout=0.1):
        super(EdgeGraphTransformerPreNLEncoderLayer, self).__init__()

        self.hidden_dim = hidden_dim
        self.heads =  heads
        
        self.self_attention = TransformerConv(self.hidden_dim, self.hidden_dim//heads, heads=heads, root_weight = False, dropout = dropout)
        
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_dim, dim_feedforward),
            nn.ReLU(),
            nn.Linear(dim_feedforward, hidden_dim)
        )
        
        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, node_embeddings, line_edge_index, edge_attr):

        src = node_embeddings
        ln = self.layer_norm1(src) 
        attention_output = self.self_attention(x = ln, edge_index=line_edge_index, edge_attr=edge_attr)
        src = src + self.dropout(attention_output) 
          
        
        ln = self.layer_norm2(src)  
        ff_output = self.feedforward(ln)
        src = src + self.dropout(ff_output)  
         
        
        return src






class EdgeGraphTransformer(nn.Module):
    def __init__(self, config, in_channels_node, out_channels=1, in_channels_edge=None, no_feature =False):
        super(EdgeGraphTransformer, self).__init__()

        self.hidden_dim = 128
        self.heads = 4
        self.num_points = config.NUM_POINT_PER_EDGE
        self.config = config
        in_channels_edge_dim = 0 if in_channels_edge == None else in_channels_edge
        dropout = 0.1
        self.num_attn_layers = 3
        self.no_feature = no_feature
        if no_feature:
            self.embedding = nn.Embedding(4096, 256)
        
        add_fea = 0
        
        self.feature_proj = nn.Linear(self.num_points * 256 + add_fea, self.hidden_dim)

        self.pair_proj = nn.Linear(self.hidden_dim  + in_channels_edge_dim , self.hidden_dim)

        if config.TOPO_VERSION=='no_attention':
            self.layers = nn.ModuleList([EdgeGraphMLPEncoderLayer(self.hidden_dim, self.heads, self.hidden_dim, dropout) for _ in range(self.num_attn_layers)])
        if config.TOPO_VERSION=='pre_nl':
            self.layers = nn.ModuleList([EdgeGraphTransformerPreNLEncoderLayer(self.hidden_dim, self.heads, self.hidden_dim, dropout) for _ in range(self.num_attn_layers)])
        if config.TOPO_VERSION=='gps':
            self.layers = nn.ModuleList([GPSConv(self.hidden_dim, GINConv(torch.nn.Sequential(torch.nn.Linear(self.hidden_dim, self.hidden_dim*2), torch.nn.ReLU(), torch.nn.Linear(self.hidden_dim*2, self.hidden_dim))), heads=self.heads, attn_dropout=dropout, dropout=dropout) for _ in range(self.num_attn_layers)])
        else:
            self.layers = nn.ModuleList([EdgeGraphTransformerEncoderLayer(self.hidden_dim, self.heads, self.hidden_dim, dropout) for _ in range(self.num_attn_layers)])

        self.fc_edge = nn.Linear(self.hidden_dim, out_channels) 

        


    def forward(self, image, feature_maps, sample_points, pairs, connected, valid, line_edges, input_size=1024, edge_attr=None):
       

        if self.no_feature:
            node_indices = torch.arange(4096)
            node_indices = node_indices.to(self.embedding.weight.device)
            feature_maps = self.embedding(node_indices).view(64, 64, 256)
            feature_maps = feature_maps.permute(2, 0, 1)
            feature_maps = feature_maps.unsqueeze(0).expand(image.shape[0], -1, -1, -1)

        B, D, H, W = feature_maps.shape
        _, N_points, _ = sample_points.shape
        num_points = self.num_points

        points = sample_points

        batch_size, n_samples, _ = pairs.shape
        pairs = pairs.view(batch_size, -1, 2)

        batch_indices = torch.arange(batch_size).view(-1, 1).expand(-1, n_samples)

        src_points = points[batch_indices, pairs[:, :, 0]]
        tgt_points = points[batch_indices, pairs[:, :, 1]]


        

        t_values = torch.linspace(0, 1, num_points)
        device = valid[0].device

        t_values_expanded = t_values.unsqueeze(0).unsqueeze(0).expand(B, n_samples, num_points).to(device)  


        x_values = src_points[:, :, 0].unsqueeze(2) + t_values_expanded * (tgt_points[:, :, 0].unsqueeze(2) - src_points[:, :, 0].unsqueeze(2))
        y_values = src_points[:, :, 1].unsqueeze(2) + t_values_expanded * (tgt_points[:, :, 1].unsqueeze(2) - src_points[:, :, 1].unsqueeze(2))

        sampled_points = torch.cat((x_values.unsqueeze(3), y_values.unsqueeze(3)), dim=3)  
        sampled_points = sampled_points.view(B, n_samples* num_points, 2)
  

        sampled_points = (sampled_points / input_size) * 2.0 - 1.0
        sampled_points = sampled_points.unsqueeze(2)

        sampled_features = F.grid_sample(feature_maps, sampled_points, mode='bilinear', align_corners=False)



        sampled_features = sampled_features.squeeze(dim=-1).permute(0, 2, 1)
        _, _, D = sampled_features.shape

        
        sampled_features = sampled_features.view(B, n_samples, num_points , D)
        sampled_features = sampled_features.reshape(B, n_samples, -1)

        _, N, _ = sample_points.shape

        sampled_features = torch.cat([data[mask] for data,mask in zip(sampled_features, valid)], dim=0)


        if edge_attr is not None:
            edge_attr = torch.cat([data[mask] for data, mask in zip(edge_attr, valid)], dim=0)

        connected = torch.cat([data[mask] for data, mask in zip(connected, valid)], dim=0)

        offset_N = [mask.sum() for mask in valid]


        line_edge_index = torch.cat([data[~torch.any(data < 0, dim=1)]+ sum(offset_N[:i]) for i, data in enumerate(line_edges)], dim=0)
        line_edge_index = torch.transpose(line_edge_index, -2, -1)



        point_features = F.relu(self.feature_proj(sampled_features))

 


        if edge_attr:
            node_embeddings = torch.cat([point_features, edge_attr], dim=-1)

        else:
      
            node_embeddings = point_features
        

        node_embeddings = F.relu(self.pair_proj(node_embeddings))


        output = node_embeddings
        if self.config.TOPO_VERSION == 'no_attention':
            for layer in self.layers:
                output = layer(output)
        elif self.config.TOPO_VERSION == 'normal':
            for layer in self.layers:
                output = layer(output, line_edge_index, edge_attr)
        elif self.config.TOPO_VERSION == 'pre_nl':
            for layer in self.layers:
                output = layer(output, line_edge_index, edge_attr)
        elif self.config.TOPO_VERSION == "gps":
            for layer in self.layers:
                output = layer(output, line_edge_index)
            


        

        edge_logits = self.fc_edge(output)
        return edge_logits, connected

class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x

class EdgeGraphormer(nn.Module):
    def __init__(self, config, in_channels_node, out_channels=1, in_channels_edge=None, no_feature =False):
        super(EdgeGraphormer, self).__init__()

        self.hidden_dim = 128
        self.heads = 4
        self.num_points = config.NUM_POINT_PER_EDGE
        self.config = config
        in_channels_edge_dim = 0 if in_channels_edge == None else in_channels_edge
        self.num_attn_layers = 3
        self.no_feature = no_feature
        if no_feature:
            self.embedding = nn.Embedding(4096, 256)

        self.feature_proj = nn.Linear(self.num_points * 256, self.hidden_dim)
        self.pair_proj = nn.Linear(self.hidden_dim  + in_channels_edge_dim , self.hidden_dim)
        self.gnn = Graphormer()

       
        


    def forward(self, image, feature_maps, sample_points, pairs, connected, valid, line_edges, input_size=1024, edge_attr=None):
        if self.no_feature:
            node_indices = torch.arange(4096)
            node_indices = node_indices.to(self.embedding.weight.device)
            feature_maps = self.embedding(node_indices).view(64, 64, 256)
            feature_maps = feature_maps.permute(2, 0, 1)
            feature_maps = feature_maps.unsqueeze(0).expand(image.shape[0], -1, -1, -1)

        B, D, H, W = feature_maps.shape
        _, N_points, _ = sample_points.shape
        num_points = self.num_points

        points = sample_points

        batch_size, n_samples, _ = pairs.shape

        print("n_samples", n_samples)
        pairs = pairs.view(batch_size, -1, 2)
        batch_indices = torch.arange(batch_size).view(-1, 1).expand(-1, n_samples)


        src_points = points[batch_indices, pairs[:, :, 0]]
        tgt_points = points[batch_indices, pairs[:, :, 1]]
       
        t_values = torch.linspace(0, 1, num_points)
        device = valid[0].device

        t_values_expanded = t_values.unsqueeze(0).unsqueeze(0).expand(B, n_samples, num_points).to(device)  
        
        x_values = src_points[:, :, 0].unsqueeze(2) + t_values_expanded * (tgt_points[:, :, 0].unsqueeze(2) - src_points[:, :, 0].unsqueeze(2))
        y_values = src_points[:, :, 1].unsqueeze(2) + t_values_expanded * (tgt_points[:, :, 1].unsqueeze(2) - src_points[:, :, 1].unsqueeze(2))
        

        sampled_points = torch.cat((x_values.unsqueeze(3), y_values.unsqueeze(3)), dim=3)  
        sampled_points = sampled_points.view(B, n_samples* num_points, 2)

        

        sampled_points = (sampled_points / input_size) * 2.0 - 1.0
        sampled_points = sampled_points.unsqueeze(2)

        



        sampled_features = F.grid_sample(feature_maps, sampled_points, mode='bilinear', align_corners=False)


        sampled_features = sampled_features.squeeze(dim=-1).permute(0, 2, 1)
        _, _, D = sampled_features.shape

        
        sampled_features = sampled_features.view(B, n_samples, num_points , D)
        sampled_features = sampled_features.reshape(B, n_samples, -1)


        _, N, _ = sample_points.shape

        sampled_features = torch.cat([data[mask] for data,mask in zip(sampled_features, valid)], dim=0)

        edge_attr = None
        if edge_attr is not None:
            edge_attr = torch.cat([data[mask] for data, mask in zip(edge_attr, valid)], dim=0)

        connected = torch.cat([data[mask] for data, mask in zip(connected, valid)], dim=0)

        offset_N = [mask.sum() for mask in valid]


        line_edge_index = torch.cat([data[~torch.any(data < 0, dim=1)]+ sum(offset_N[:i]) for i, data in enumerate(line_edges)], dim=0)
        line_edge_index = torch.transpose(line_edge_index, -2, -1)

        point_features = F.relu(self.feature_proj(sampled_features))


        if edge_attr:
            node_embeddings = torch.cat([point_features, edge_attr], dim=-1)
        else:
            node_embeddings = point_features
        

        node_embeddings = F.relu(self.pair_proj(node_embeddings))

        print(node_embeddings.shape,"out")


        edge_logits= self.gnn(node_embeddings, line_edge_index)
        return edge_logits, connected
       

class NodeGraphTransformer(nn.Module):
    def __init__(self, config, in_channels_node, out_channels=1, in_channels_edge=None, no_feature =False):
        super(NodeGraphTransformer, self).__init__()

        self.hidden_dim = 128
        self.heads = 4
        self.config = config
        in_channels_edge_dim = 0 if in_channels_edge == None else in_channels_edge
        dropout = 0.1
        self.num_attn_layers = 3
        self.no_feature = no_feature
        if no_feature:
            self.embedding = nn.Embedding(4096, 256)

        self.feature_proj = nn.Linear(256, self.hidden_dim)
       
        self.pair_proj = nn.Linear(self.hidden_dim  + in_channels_edge_dim , self.hidden_dim)

        self.layers = nn.ModuleList([EdgeGraphTransformerEncoderLayer(self.hidden_dim, self.heads, self.hidden_dim, dropout) for _ in range(self.num_attn_layers)])

        self.fc_edge = MLP(self.hidden_dim*2, self.hidden_dim, out_channels, 3)
        


    def forward(self, image, feature_maps, sample_points, pairs, connected, valid, line_edges, input_size=1024, edge_attr=None):
       
        B, D, H, W = feature_maps.shape
        _, N_points, _ = sample_points.shape

        points = sample_points

        sample_points = (sample_points / input_size) * 2.0 - 1.0

        sample_points = sample_points.unsqueeze(2)

        sampled_features = F.grid_sample(feature_maps, sample_points, mode='bilinear', align_corners=False)
        
        point_features = sampled_features.squeeze(dim=-1).permute(0, 2, 1)
        edge_index =  torch.transpose(pairs, -2, -1)


        x = point_features
        _, N, _ = x.shape

        points = torch.cat([data for data in points], dim=0)

        x = torch.cat([data for data in x], dim=0)

        edge_index = torch.cat([data[:, mask] + N * i for i, (data, mask) in enumerate(zip(edge_index, valid))], dim=1)

        edge_attr = None
        if edge_attr is not None:
            edge_attr = torch.cat([data[mask] for data, mask in zip(edge_attr, valid)], dim=0)

        connected = torch.cat([data[mask] for data, mask in zip(connected, valid)], dim=0)
        
        node_embeddings = F.relu(self.feature_proj(x))

        output = node_embeddings
        for layer in self.layers:
            output = layer(output, edge_index, edge_attr)
        
        edge_embeddings = torch.cat([output[edge_index[0]], output[edge_index[1]]], dim=-1)  
        
        edge_logits = self.fc_edge(edge_embeddings)
        return edge_logits, connected




class RelationFormer(nn.Module):
    def __init__(self, config, in_channels_node, out_channels=1, in_channels_edge=None, no_feature =False):
        super(RelationFormer, self).__init__()

        self.hidden_dim = 128
        self.heads = 4
        self.config = config
        in_channels_edge_dim = 0 if in_channels_edge == None else in_channels_edge
        dropout = 0.1
        self.num_attn_layers = 3
        self.no_feature = no_feature
        if no_feature:
            self.embedding = nn.Embedding(4096, 256)

        self.feature_proj = nn.Linear(256, self.hidden_dim)
       
        self.pair_proj = nn.Linear(self.hidden_dim  + in_channels_edge_dim , self.hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.heads,
            dim_feedforward=self.hidden_dim,
            dropout=0.1,
            activation='relu',
            batch_first=True  
        )
        
        if self.config.TOPONET_VERSION != 'no_transformer':
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.num_attn_layers)

        self.relation_embed  = MLP(self.hidden_dim*3, self.hidden_dim, out_channels, 3)

        


    def forward(self, image, feature_maps, sample_points, pairs, connected, valid, line_edges, input_size=1024, edge_attr=None):
        
       
        B, D, H, W = feature_maps.shape
        _, N_points, _ = sample_points.shape

        points = sample_points

        sample_points = (sample_points / input_size) * 2.0 - 1.0

        sample_points = sample_points.unsqueeze(2)

        sampled_features = F.grid_sample(feature_maps, sample_points, mode='bilinear', align_corners=False)
        
        point_features = sampled_features.squeeze(dim=-1).permute(0, 2, 1)
        edge_index =  torch.transpose(pairs, -2, -1)


        x = point_features
        _, N, _ = x.shape

        points = torch.cat([data for data in points], dim=0)

        x = torch.cat([data for data in x], dim=0)

        edge_index = torch.cat([data[:, mask] + N * i for i, (data, mask) in enumerate(zip(edge_index, valid))], dim=1)

        edge_attr = None
        if edge_attr is not None:
            edge_attr = torch.cat([data[mask] for data, mask in zip(edge_attr, valid)], dim=0)

        connected = torch.cat([data[mask] for data, mask in zip(connected, valid)], dim=0)
        
        node_embeddings = F.relu(self.feature_proj(x))

        node_embeddings = torch.cat([node_embeddings, node_embeddings.mean(axis=0).unsqueeze(0)], axis = 0)
       

        output = self.transformer_encoder(node_embeddings)
        
        edge_embeddings = torch.cat([output[edge_index[0]], output[edge_index[1]],output[-1].unsqueeze(0).repeat(len(edge_index[0]), 1)], dim=-1)  
        
        edge_logits = self.relation_embed(edge_embeddings)
        return edge_logits, connected

    

class Any2Graph(nn.Module):
    def __init__(self, config, in_channels_node, out_channels=1, in_channels_edge=None, no_feature =False):
        super(Any2Graph, self).__init__()

        self.hidden_dim = 128
        self.heads = 4
        self.config = config
        in_channels_edge_dim = 0 if in_channels_edge == None else in_channels_edge
        dropout = 0.1
        self.num_attn_layers = 3
        self.no_feature = no_feature
        if no_feature:
            self.embedding = nn.Embedding(4096, 256)

        self.feature_proj = nn.Linear(256, self.hidden_dim)
       
        self.pair_proj = nn.Linear(self.hidden_dim  + in_channels_edge_dim , self.hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.heads,
            dim_feedforward=self.hidden_dim,
            dropout=0.1,
            activation='relu',
            batch_first=True 
        )
        
        if self.config.TOPONET_VERSION != 'no_transformer':
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.num_attn_layers)


        self.head_A_1 = MLP(input_dim=self.hidden_dim,hidden_dim=2*self.hidden_dim,output_dim=self.hidden_dim,num_layers=3)
                                        
        self.head_A_2 = MLP(input_dim=self.hidden_dim,hidden_dim=self.hidden_dim//2,output_dim=1,num_layers=3)  

        


    def forward(self, image, feature_maps, sample_points, pairs, connected, valid, line_edges, input_size=1024, edge_attr=None):
       
        B, D, H, W = feature_maps.shape
        _, N_points, _ = sample_points.shape

        points = sample_points

        sample_points = (sample_points / input_size) * 2.0 - 1.0

        
        
        sample_points = sample_points.unsqueeze(2)

        sampled_features = F.grid_sample(feature_maps, sample_points, mode='bilinear', align_corners=False)
        
        point_features = sampled_features.squeeze(dim=-1).permute(0, 2, 1)
        edge_index =  torch.transpose(pairs, -2, -1)


        x = point_features
        _, N, _ = x.shape

        points = torch.cat([data for data in points], dim=0)

        x = torch.cat([data for data in x], dim=0)

        edge_index = torch.cat([data[:, mask] + N * i for i, (data, mask) in enumerate(zip(edge_index, valid))], dim=1)

        edge_attr = None
        if edge_attr is not None:
            edge_attr = torch.cat([data[mask] for data, mask in zip(edge_attr, valid)], dim=0)

        connected = torch.cat([data[mask] for data, mask in zip(connected, valid)], dim=0)
        
        node_embeddings = F.relu(self.feature_proj(x))

        node_embeddings = torch.cat([node_embeddings, node_embeddings.mean(axis=0).unsqueeze(0)], axis = 0)
  
        output = self.transformer_encoder(node_embeddings)

        x = self.head_A_1(output)

        E = output[edge_index[0]] + output[edge_index[1]]
        
        edge_logits = self.head_A_2(E)

        return edge_logits, connected

    

class DeeplabV3WithResNet101Encoder(nn.Module):
    def __init__(self, prompt_embed_dim):
        super(DeeplabV3WithResNet101Encoder, self).__init__()

        deeplabv3_resnet101 = segmentation.deeplabv3_resnet101(pretrained=True)
        self.img_size=1024
        
        self.encoder = deeplabv3_resnet101.backbone
        self.reduce_channels = nn.Conv2d(2048, prompt_embed_dim, kernel_size=1, stride=2)

    def forward(self, x):
        encoder_output = self.encoder(x)
        feature_map = encoder_output['out']  
        reduced_feature_map = self.reduce_channels(feature_map)
        return reduced_feature_map
    


class LineGraph2Road(nn.Module):
    def __init__(self, config, prompt_embed_dim = 256):
        super(LineGraph2Road, self).__init__()

        self.register_buffer("pixel_mean", torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1), False)
        
        image_size = 1024 
        self.image_size = image_size
        self.config = config

        vit_patch_size = 16
        image_embedding_size = image_size // vit_patch_size

        if config.SAM:
            assert config.SAM_VERSION in { 'vit_b', 'vit_l', 'vit_h'}
            if config.SAM_VERSION == 'vit_b':
                encoder_embed_dim=768
                encoder_depth=12
                encoder_num_heads=12
                encoder_global_attn_indexes=[2, 5, 8, 11]
            

            self.image_encoder = ImageEncoderViT(
                depth=encoder_depth,
                embed_dim=encoder_embed_dim,
                img_size=image_size,
                mlp_ratio=4,
                norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
                num_heads=encoder_num_heads,
                patch_size=vit_patch_size,
                qkv_bias=True,
                use_rel_pos=True,
                global_attn_indexes=encoder_global_attn_indexes,
                window_size=14,
                out_chans=prompt_embed_dim,
            )

            if config.SAM_CKPT_PATH:
                self.load_pretrained_weights(config.SAM_CKPT_PATH)
        elif config.EFFICIENT_SAM:
            encoder_embed_dim=384
            encoder_patch_size = 16
            encoder_depth = 12
            encoder_num_heads = 6
            encoder_mlp_ratio = 4.0
            encoder_neck_dims = [256, 256]
            
            activation = "gelu"
            normalization_type = "layer_norm"

            assert activation == "relu" or activation == "gelu"
            if activation == "relu":
                activation_fn = nn.ReLU
            else:
                activation_fn = nn.GELU

            self.image_encoder = EfficientImageEncoderViT(
                img_size=image_size,
                patch_size=encoder_patch_size,
                in_chans=3,
                patch_embed_dim=encoder_embed_dim,
                normalization_type=normalization_type,
                depth=encoder_depth,
                num_heads=encoder_num_heads,
                mlp_ratio=encoder_mlp_ratio,
                neck_dims=encoder_neck_dims,
                act_layer=activation_fn,
            )
            if config.EFFICIENT_SAM_CKPT_PATH:
                self.load_pretrained_efficient_weights(config.EFFICIENT_SAM_CKPT_PATH)

        
        elif config.RESNET:
            self.image_encoder = DeeplabV3WithResNet101Encoder(prompt_embed_dim)
        

        if self.config.USE_SAM_DECODER:
            self.prompt_encoder=PromptEncoder(
                embed_dim=prompt_embed_dim,
                image_embedding_size=(image_embedding_size, image_embedding_size),
                input_image_size=(image_size, image_size),
                mask_in_chans=16,
            )
            out = 2
            
            if config.OVERPASS:
                out += 1

            self.mask_decoder=MaskDecoder(
                num_multimask_outputs=out,
                transformer=TwoWayTransformer(
                    depth=2,
                    embedding_dim=prompt_embed_dim,
                    mlp_dim=2048,
                    num_heads=8,
                ),
                transformer_dim=prompt_embed_dim,
                iou_head_depth=3,
                iou_head_hidden_dim=256,
            )
        else:
            out = 2
            if config.OVERPASS:
                out += 1

            activation = nn.GELU
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(prompt_embed_dim, 128, kernel_size=2, stride=2),
                LayerNorm2d(128),
                activation(),
                nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
                activation(),
                nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
                activation(),
                nn.ConvTranspose2d(32, out, kernel_size=2, stride=2),
            )
        
        

        encoder_output_dim = prompt_embed_dim

        if self.config.TOPOGT:
            self.topo_net = EdgeGraphTransformer(config, encoder_output_dim)
        elif self.config.TOPOGTNoLG:
            self.topo_net = NodeGraphTransformer(config, encoder_output_dim)
        elif self.config.Graphormer:
            self.topo_net = EdgeGraphormer(config, encoder_output_dim)
        elif self.config.RelationFormer:
            self.topo_net = RelationFormer(config, encoder_output_dim)
        elif self.config.Any2Graph:
            self.topo_net = Any2Graph(config, encoder_output_dim)
            
            


    def load_pretrained_weights(self, checkpoint_path):
        """
        Loads pre-trained weights from a given checkpoint file path.
        Matches the model's parameters with the checkpoint's parameters, loading only matched ones.
        """
        try:
            with open(checkpoint_path, "rb") as f:
                ckpt_state_dict = torch.load(f, map_location='cpu')

            matched_names = []
            mismatch_names = []
            state_dict_to_load = {}

            for k, v in self.named_parameters():
                if k in ckpt_state_dict and v.shape == ckpt_state_dict[k].shape:
                    matched_names.append(k)
                    state_dict_to_load[k] = ckpt_state_dict[k]
                else:
                    mismatch_names.append(k)

            print("###### Matched params ######")
            pprint.pprint(matched_names)
            print("###### Mismatched params ######")
            pprint.pprint(mismatch_names)

            self.matched_param_names = set(matched_names)
            self.load_state_dict(state_dict_to_load, strict=False)

        except Exception as e:
            print(f"Error loading checkpoint from {checkpoint_path}: {e}")
    
    def load_pretrained_efficient_weights(self, checkpoint_path):
        with open(checkpoint_path, "rb") as f:
            ckpt_state_dict = torch.load(f, map_location="cpu")

        encoder_prefix = "image_encoder."

        matched_names = []
        mismatch_names = []
        state_dict_to_load = {}


        for k, v in self.image_encoder.named_parameters():  # assuming 'encoder' is your encoder module
            ckpt_key = encoder_prefix + k
            if ckpt_key in ckpt_state_dict['model']:
                print(k, v.shape, ckpt_state_dict['model'][ckpt_key].shape)
            if ckpt_key in ckpt_state_dict['model'] and v.shape == ckpt_state_dict['model'][ckpt_key].shape:
                matched_names.append(k)
                state_dict_to_load[k] = ckpt_state_dict['model'][ckpt_key]
            else:
                mismatch_names.append(k)

        print("###### Matched encoder params ######")
        pprint.pprint(matched_names)
        print("###### Mismatched encoder params ######")
        pprint.pprint(mismatch_names)


        self.image_encoder.load_state_dict(state_dict_to_load, strict=False)

    
    def forward(self, rgb, graph_points, pairs, connected, valid, line_edges):
        x = rgb.permute(0, 3, 1, 2)
        x = (x - self.pixel_mean) / self.pixel_std

        x1 = self.image_encoder(x)



        
        

        if self.config.USE_SAM_DECODER:

            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=None,
                masks=None,
            )

            # Predict masks
            x2, _ = self.mask_decoder(
                image_embeddings=x1,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=True,
            )
            x2 = F.interpolate(
                x2,
                (self.image_encoder.img_size, self.image_encoder.img_size),
                mode="bilinear",
                align_corners=False,
            )

                
        else:
            x2 = self.decoder(x1)

            

        x2 = x2.permute(0, 2, 3, 1)

        if not self.config.TRAIN_END2END:
            return x2, x1, None, None, None

        if self.config.TOPOGT:

            topo_logits, connected_2 = self.topo_net(x, x1, graph_points, pairs, connected, valid, line_edges)
            topo_scores = torch.sigmoid(topo_logits)
        elif self.config.TOPOGTNoLG:
            topo_logits, connected_2 = self.topo_net(x, x1, graph_points, pairs, connected, valid, line_edges)
            topo_scores = torch.sigmoid(topo_logits)
        elif self.config.Graphormer:
            topo_logits, connected_2 = self.topo_net(x, x1, graph_points, pairs, connected, valid, line_edges)
            topo_scores = torch.sigmoid(topo_logits)
        elif self.config.RelationFormer:
            topo_logits, connected_2 = self.topo_net(x, x1, graph_points, pairs, connected, valid, line_edges)
            topo_scores = torch.sigmoid(topo_logits)
        elif self.config.Any2Graph:
            topo_logits, connected_2 = self.topo_net(x, x1, graph_points, pairs, connected, valid, line_edges)
            topo_scores = torch.sigmoid(topo_logits)

        else:
            topo_logits, topo_scores, connected_2 = None, None, None
        return x2, topo_logits, topo_scores, connected_2
    
    def infer(self, rgb,):
       

        x = rgb.permute(0, 3, 1, 2)
        x = (x - self.pixel_mean) / self.pixel_std

        x1 = self.image_encoder(x)


        if self.config.USE_SAM_DECODER:

            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=None,
                masks=None,
            )

            x2, _ = self.mask_decoder(
                image_embeddings=x1,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=True,
            )
            x2 = F.interpolate(
                x2,
                (self.image_encoder.img_size, self.image_encoder.img_size),
                mode="bilinear",
                align_corners=False,
            )
        else:
            x2 = self.decoder(x1)
        x2 = x2.permute(0, 2, 3, 1)


        

        return x2, x1
