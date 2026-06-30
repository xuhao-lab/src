import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from torchvision.models import mobilenet_v3_large
from torchvision.models._utils import IntermediateLayerGetter


# 结构感知交互模块
class DeformableInteractiveAttention(nn.Module):
    def __init__(self, in_channels, distortionmode=False, downsample_mode="pool_conv"):
        super().__init__()
        self.in_channels = in_channels
        self.distortionmode = distortionmode
        self.downsample_mode = downsample_mode

        self.conv_mask = nn.Conv2d(2, 1, 3, 1, 1)
        self.sigmoid = nn.Sigmoid()
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

        # 残差缩放系数
        self.res_scale = nn.Parameter(torch.tensor(1.0))
        # 维度对齐投影
        self.res_proj = nn.Conv2d(in_channels, in_channels, 1, 1, 0)
        # 初始化优化：防止权重过大导致数值爆炸
        nn.init.kaiming_normal_(self.res_proj.weight, mode='fan_in', nonlinearity='relu')
        nn.init.constant_(self.res_proj.bias, 0.)

        if downsample_mode == "pool_conv":
            self.pool_avg = nn.AvgPool2d(2, 2)
            self.pool_max = nn.MaxPool2d(2, 2)
            self.downavg = nn.Conv2d(1, 1, 3, 1, 1)
            self.downmax = nn.Conv2d(1, 1, 3, 1, 1)
            # 初始化优化
            nn.init.kaiming_normal_(self.downavg.weight, mode='fan_in', nonlinearity='relu')
            nn.init.kaiming_normal_(self.downmax.weight, mode='fan_in', nonlinearity='relu')
            nn.init.constant_(self.downavg.bias, 0.)
            nn.init.constant_(self.downmax.bias, 0.)

        if self.distortionmode:
            self.d_conv_avg = nn.Conv2d(1, 1, 3, 1, 1)
            self.d_conv_max = nn.Conv2d(1, 1, 3, 1, 1)
            nn.init.constant_(self.d_conv_avg.weight, 0)
            nn.init.constant_(self.d_conv_max.weight, 0)
            nn.init.constant_(self.d_conv_avg.bias, 0.)
            nn.init.constant_(self.d_conv_max.bias, 0.)
            self.lambda1 = nn.Parameter(torch.tensor(0.4))
            self.lambda2 = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        # 保存残差
        residual = self.res_proj(x)
        B, C, H, W = x.shape
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out = torch.max(x, dim=1, keepdim=True)[0]

        avg_out_down = self.downavg(self.pool_avg(avg_out))
        max_out_down = self.downmax(self.pool_max(max_out))

        if self.distortionmode:
            d_avg = torch.sigmoid(self.d_conv_avg(avg_out_down))
            d_max = torch.sigmoid(self.d_conv_max(max_out_down))
            max_out_down = d_avg * max_out_down
            avg_out_down = d_max * avg_out_down

        avg_out_up = self.upsample(avg_out_down)
        max_out_up = self.upsample(max_out_down)

        mask_input = torch.cat([avg_out_up, max_out_up], dim=1)
        mask = self.sigmoid(self.conv_mask(mask_input))
        att_out = x * mask

        res_scale = torch.clamp(self.res_scale, 0.0, 1.0)
        return att_out + res_scale * residual


# 窗口注意力模块
class WindowAttentionLocalEnhancement(nn.Module):
    def __init__(self, hidden_dim=256, window_size=16, num_heads=4, dropout_rate=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.eps = 1e-8

        # 输入层归一化
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.softmax = nn.Softmax(dim=-1)
        self.attn_dropout = nn.Dropout(dropout_rate)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)

        # 残差缩放系数
        self.res_scale = nn.Parameter(torch.tensor(1.0))
        # 初始化优化
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.constant_(self.q_proj.bias, 0.)
        nn.init.constant_(self.k_proj.bias, 0.)
        nn.init.constant_(self.v_proj.bias, 0.)

    def split_windows(self, x):
        B, H, W, C = x.shape
        x = x.view(B, H // self.window_size, self.window_size, W // self.window_size, self.window_size, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        num_windows = (H // self.window_size) * (W // self.window_size)
        return x.view(B * num_windows, self.window_size, self.window_size, C), num_windows

    def merge_windows(self, windows, num_windows, B, H, W):
        Wh = Ww = self.window_size
        windows = windows.view(B, H // Wh, W // Ww, Wh, Ww, self.hidden_dim)
        x = windows.permute(0, 1, 3, 2, 4, 5).contiguous()
        return x.view(B, H, W, self.hidden_dim)

    def forward(self, x):
        # 保存原始残差
        residual = x
        B, C, H, W = x.shape

        # 维度转换 + Pre-Norm
        x = x.permute(0, 2, 3, 1).contiguous()  # [B, H, W, C]
        x = self.input_norm(x)

        windows, num_windows = self.split_windows(x)
        Bw, Wh, Ww, Cw = windows.shape
        window_flat = windows.view(Bw, Wh * Ww, Cw)

        q = self.q_proj(window_flat).view(Bw, Wh * Ww, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(window_flat).view(Bw, Wh * Ww, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(window_flat).view(Bw, Wh * Ww, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (math.sqrt(self.head_dim) + self.eps)
        attn_scores = torch.clamp(attn_scores, -5.0, 5.0)  # 核心：防止分数过大导致NaN

        attn_weights = self.softmax(attn_scores)
        attn_weights = self.attn_dropout(attn_weights)

        window_v = torch.matmul(attn_weights, v).permute(0, 2, 1, 3).contiguous().view(Bw, Wh * Ww, Cw)
        x_merged = self.merge_windows(window_v, num_windows, B, H, W)

        x_proj = self.out_proj(x_merged)
        x_proj = self.layer_norm(x_proj)

        x_out = x_proj.permute(0, 3, 1, 2).contiguous()
        res_scale = torch.clamp(self.res_scale, 0.0, 1.0)
        return x_out + res_scale * residual


# 跨尺度交互模块
class CVIM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.scale = c ** -0.5
        self.eps = 1e-8  # 新增：防止除零

        # 左分支投影
        self.l_proj1 = nn.Sequential(
            nn.Conv2d(c, c, 1, 1, 0),
            nn.BatchNorm2d(c),  # 新增BN提升稳定性
            nn.Conv2d(c, c, 3, 1, 1, groups=c)
        )
        self.r_proj1 = nn.Sequential(
            nn.Conv2d(c, c, 1, 1, 0),
            nn.BatchNorm2d(c),
            nn.Conv2d(c, c, 3, 1, 1, groups=c)
        )
        self.l_proj2 = nn.Sequential(
            nn.Conv2d(c, c, 1, 1, 0),
            nn.BatchNorm2d(c),
            nn.Conv2d(c, c, 3, 1, 1, groups=c)
        )
        self.r_proj2 = nn.Sequential(
            nn.Conv2d(c, c, 1, 1, 0),
            nn.BatchNorm2d(c),
            nn.Conv2d(c, c, 3, 1, 1, groups=c)
        )
        self.l_proj3 = nn.Conv2d(c, c, 1, 1, 0)
        self.r_proj3 = nn.Conv2d(c, c, 1, 1, 0)

        # 双分支独立残差缩放
        self.res_scale_l = nn.Parameter(torch.tensor(1.0))
        self.res_scale_r = nn.Parameter(torch.tensor(1.0))

        # 输入层归一化
        self.norm_l = nn.BatchNorm2d(c)
        self.norm_r = nn.BatchNorm2d(c)

    def forward(self, x_l, x_r):
        # 保存原始残差
        residual_l = x_l
        residual_r = x_r

        # Pre-Norm
        x_l_norm = self.norm_l(x_l)
        x_r_norm = self.norm_r(x_r)

        Q_l = self.l_proj1(x_l_norm).permute(0, 2, 3, 1)
        Q_r_T = self.r_proj1(x_r_norm).permute(0, 2, 1, 3)
        attention = torch.matmul(Q_l, Q_r_T) * (self.scale + self.eps)
        attention = torch.clamp(attention, -5.0, 5.0)

        V_l = self.l_proj2(x_l_norm).permute(0, 2, 3, 1)
        V_r = self.l_proj2(x_r_norm).permute(0, 2, 3, 1)
        F_r2l = torch.matmul(torch.softmax(attention, dim=-1) + self.eps, V_r)
        F_l2r = torch.matmul(torch.softmax(attention.permute(0, 1, 3, 2), dim=-1) + self.eps, V_l)

        F_r2l = self.l_proj3(F_r2l.permute(0, 3, 1, 2))
        F_l2r = self.r_proj3(F_l2r.permute(0, 3, 1, 2))

        # 双分支独立残差连接
        res_scale_l = torch.clamp(self.res_scale_l, 0.0, 1.0)
        res_scale_r = torch.clamp(self.res_scale_r, 0.0, 1.0)
        out_l = residual_l + res_scale_l * F_r2l
        out_r = residual_r + res_scale_r * F_l2r
        return out_l, out_r


# 自注意力层
class CustomSelfAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads, dropout_rate):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = math.sqrt(self.head_dim)
        self.eps = 1e-8  #

        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.attn_drop = nn.Dropout(dropout_rate)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.proj_drop = nn.Dropout(dropout_rate)
        self.norm = nn.LayerNorm(hidden_dim)

        # 残差缩放+数值稳定系数
        self.res_scale = nn.Parameter(torch.tensor(1.0))

        # 初始化优化
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.constant_(self.qkv.bias, 0.)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.constant_(self.proj.bias, 0.)

    def forward(self, x):
        residual = x
        B, N, C = x.shape

        x_norm = self.norm(x)
        qkv = self.qkv(x_norm).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) / (self.scale + self.eps)
        attn = torch.clamp(attn, -5.0, 5.0)  # 核心修改
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        # 残差连接
        res_scale = torch.clamp(self.res_scale, 0.0, 1.0)
        x = x + res_scale * residual
        return x, attn


# 自定义Transformer层
class AttentionOutputTransformerLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="gelu", batch_first=True):
        super().__init__()
        self.self_attn = CustomSelfAttention(d_model, nhead, dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout2 = nn.Dropout(dropout)

        # Pre-Norm模式
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = dropout
        self.activation = F.gelu if activation == "gelu" else F.relu

        # FFN残差缩放
        self.ffn_res_scale = nn.Parameter(torch.tensor(1.0))

        # 初始化优化
        nn.init.xavier_uniform_(self.linear1.weight)
        nn.init.constant_(self.linear1.bias, 0.)
        nn.init.xavier_uniform_(self.linear2.weight)
        nn.init.constant_(self.linear2.bias, 0.)

    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        src2, attn_weights = self.self_attn(self.norm1(src))
        src = src + self.dropout1(src2)

        src2 = self.linear2(self.dropout1(self.activation(self.linear1(self.norm2(src)))))
        ffn_res_scale = torch.clamp(self.ffn_res_scale, 0.0, 1.0)
        src = src + ffn_res_scale * self.dropout2(src2)
        return src, attn_weights


# PartAttentionSelector
class PartAttentionSelector(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, attn_weights):
        attn_fused = attn_weights.sum(dim=1)
        cls_attn = attn_fused[:, :, 0]

        top_k = min(128, cls_attn.shape[-1])
        max_value, max_inx = torch.topk(cls_attn, top_k, dim=-1)

        patch_num = cls_attn.shape[-1]
        H = int(math.sqrt(patch_num)) if math.sqrt(patch_num).is_integer() else int(math.sqrt(patch_num)) + 1
        attention_map = cls_attn.view(-1, H, H).unsqueeze(1)

        return cls_attn, max_inx, max_value, attention_map


# 构建图结构
class RelativeCoordAdjBuilder(nn.Module):
    def __init__(self):
        super().__init__()
        self.eps = 1e-8

    def build_basic_label(self, size):
        basic_label = np.array([[(i, j) for j in range(size)] for i in range(size)])
        return basic_label

    def forward(self, attention_map):
        N, C, H, W = attention_map.shape
        mask = torch.sum(attention_map, dim=1)

        mask_flat = mask.view(N, H * W)
        thresholds = torch.mean(mask_flat, dim=1, keepdim=True)
        binary_mask = (mask_flat > thresholds).float()

        masked_x = attention_map * binary_mask.view(N, 1, H, W)
        masked_x_flat = masked_x.view(N, 1, H * W).transpose(1, 2)
        _, anchor_idx = torch.max(torch.mean(masked_x_flat, dim=-1), dim=-1)

        basic_label = torch.from_numpy(self.build_basic_label(H)).float().to(attention_map.device)
        label = basic_label.unsqueeze(0).expand(N, H, W, 2).view(N, H * W, 2)

        basic_index = torch.arange(N).to(attention_map.device)
        anchor_coord = label[basic_index, anchor_idx, :].unsqueeze(1)

        relative_coord = label - anchor_coord
        relative_coord = relative_coord / (H + self.eps)
        relative_coord = torch.clamp(relative_coord, -1.0, 1.0)  # 核心修改

        relative_dist = torch.sqrt(torch.sum(relative_coord ** 2 + self.eps, dim=-1))
        relative_angle = torch.atan2(relative_coord[..., 1] + self.eps, relative_coord[..., 0] + self.eps)
        relative_angle = (relative_angle / np.pi + 1) / 2

        relative_dist = relative_dist * binary_mask
        relative_angle = relative_angle * binary_mask

        pos_weight = torch.mean(masked_x_flat, dim=-1)
        top_k = min(128, pos_weight.shape[-1])
        topk_weight, topk_idx = torch.topk(pos_weight, k=top_k, dim=1)

        pos_weight_topk = topk_weight.unsqueeze(2)
        adj = torch.matmul(pos_weight_topk, pos_weight_topk.transpose(1, 2))
        adj = adj / (adj.sum(dim=-1, keepdim=True) + self.eps)
        adj = torch.clamp(adj, 0.0, 10.0)

        coord_feat = torch.cat([relative_dist.unsqueeze(2), relative_angle.unsqueeze(2)], dim=-1)
        coord_feat_topk = torch.gather(coord_feat, 1, topk_idx.unsqueeze(-1).expand(-1, -1, 2))

        return coord_feat_topk, anchor_coord, adj, anchor_idx, top_k


# 图卷积
class GraphConvolution(nn.Module):
    def __init__(self, in_features=2, out_features=128, dropout=0.1):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features))
        self.relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

        self.residual_proj = nn.Linear(in_features, out_features) if in_features != out_features else nn.Identity()
        self.bn = nn.BatchNorm1d(out_features)
        self.res_scale = nn.Parameter(torch.tensor(1.0))
        self.eps = 1e-8

        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x, adj):
        residual = self.residual_proj(x)
        support = torch.matmul(x, self.weight)

        output = torch.matmul(adj + self.eps, support) + self.bias
        output = self.bn(output.transpose(1, 2)).transpose(1, 2)  # BN在特征维度
        output = self.dropout(self.relu(output))
        output = torch.clamp(output, -10.0, 10.0)  # 核心修改

        # 残差连接
        res_scale = torch.clamp(self.res_scale, 0.0, 1.0)
        output = output + res_scale * residual
        return output


# PostGCNTransformer
class PostGCNTransformer(nn.Module):
    def __init__(self, hidden_dim=128, num_heads=2, dropout_rate=0.1):
        super().__init__()
        self.input_norm = nn.LayerNorm(hidden_dim)  # Pre-Norm
        self.encoder = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 2,
                dropout=dropout_rate,
                activation="gelu",
                batch_first=True
            ),
            num_layers=1
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.proj = nn.Linear(hidden_dim, 256)
        self.res_proj = nn.Linear(hidden_dim, 256)

        # 双残差缩放
        self.enc_res_scale = nn.Parameter(torch.tensor(1.0))
        self.proj_res_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        # Transformer残差
        residual_enc = x
        x_norm = self.input_norm(x)
        x_trans = self.encoder(x_norm)
        # 限制缩放
        enc_res_scale = torch.clamp(self.enc_res_scale, 0.0, 1.0)
        x_trans = x_trans + enc_res_scale * residual_enc

        # 投影残差
        residual_proj = self.res_proj(x_trans)
        x_norm = self.norm(x_trans)
        x_proj = self.proj(x_norm)
        # 限制缩放
        proj_res_scale = torch.clamp(self.proj_res_scale, 0.0, 1.0)
        x_proj = x_proj + proj_res_scale * residual_proj

        return x_proj


# 普通交叉注意力
class VanillaCrossAttention(nn.Module):
    def __init__(self, in_dim=256, reduce_dim=64, dropout_rate=0.1):
        super().__init__()
        self.in_dim = in_dim
        self.reduce_dim = reduce_dim
        self.scale = math.sqrt(reduce_dim)
        self.eps = 1e-8

        self.q_proj = nn.Linear(in_dim, reduce_dim)
        self.k_proj = nn.Linear(in_dim, reduce_dim)
        self.v_proj = nn.Linear(in_dim, reduce_dim)

        self.restore = nn.Linear(reduce_dim, in_dim)
        self.dropout = nn.Dropout(dropout_rate)
        self.softmax = nn.Softmax(dim=-1)
        self.pool = nn.AdaptiveAvgPool1d(1)

        # 双分支残差缩放
        self.res_scale1 = nn.Parameter(torch.tensor(1.0))
        self.res_scale2 = nn.Parameter(torch.tensor(1.0))

        # 输入归一化
        self.norm1 = nn.LayerNorm(in_dim)
        self.norm2 = nn.LayerNorm(in_dim)

        # 初始化优化
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.constant_(self.q_proj.bias, 0.)
        nn.init.constant_(self.k_proj.bias, 0.)
        nn.init.constant_(self.v_proj.bias, 0.)

    def forward(self, scale1, scale2):
        residual1 = scale1
        residual2 = scale2

        scale1_norm = self.norm1(scale1)
        scale2_norm = self.norm2(scale2)

        q1 = self.q_proj(scale1_norm)
        k2 = self.k_proj(scale2_norm)
        v2 = self.v_proj(scale2_norm)

        q2 = self.q_proj(scale2_norm)
        k1 = self.k_proj(scale1_norm)
        v1 = self.v_proj(scale1_norm)

        # 数值稳定：添加eps + 限制注意力分数
        attn1 = torch.matmul(q1, k2.transpose(-2, -1)) / (self.scale + self.eps)
        attn1 = torch.clamp(attn1, -5.0, 5.0)  # 核心修改
        attn1 = self.softmax(attn1)
        attn1 = self.dropout(attn1)
        cross1 = torch.matmul(attn1, v2)

        attn2 = torch.matmul(q2, k1.transpose(-2, -1)) / (self.scale + self.eps)
        attn2 = torch.clamp(attn2, -5.0, 5.0)  # 核心修改
        attn2 = self.softmax(attn2)
        attn2 = self.dropout(attn2)
        cross2 = torch.matmul(attn2, v1)

        # 残差连接
        res_scale1 = torch.clamp(self.res_scale1, 0.0, 1.0)
        res_scale2 = torch.clamp(self.res_scale2, 0.0, 1.0)
        cross1_restore = self.restore(cross1) + res_scale1 * residual1
        cross2_restore = self.restore(cross2) + res_scale2 * residual2

        fuse1 = self.pool(cross1_restore.permute(0, 2, 1)).squeeze(-1)
        fuse2 = self.pool(cross2_restore.permute(0, 2, 1)).squeeze(-1)
        out = (fuse1 + fuse2) / 2
        return out


# 双分支GCN-Transformer模块
class GCNTransformerBranch(nn.Module):
    def __init__(self, hidden_dim=256, gcn_hidden=128, num_heads=2, dropout_rate=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gcn_hidden = gcn_hidden

        # 多尺度卷积+BN
        self.scale1_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1, groups=hidden_dim),
            nn.BatchNorm2d(hidden_dim)
        )
        self.scale2_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 9, 1, 4, groups=hidden_dim),
            nn.BatchNorm2d(hidden_dim)
        )
        self.linear_embed = nn.Linear(hidden_dim, hidden_dim)

        self.cvim = CVIM(c=hidden_dim)
        self.attn_transformer_layer = AttentionOutputTransformerLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout_rate,
            activation="gelu",
            batch_first=True
        )
        self.part_selector = PartAttentionSelector()
        self.adj_builder = RelativeCoordAdjBuilder()

        self.gcn = GraphConvolution(in_features=2, out_features=gcn_hidden)
        self.post_gcn_transformer = PostGCNTransformer(hidden_dim=gcn_hidden, num_heads=num_heads)
        self.cross_sim = VanillaCrossAttention(
            in_dim=hidden_dim, reduce_dim=64, dropout_rate=dropout_rate
        )

        # 多尺度残差缩放
        self.scale_res_scale1 = nn.Parameter(torch.tensor(1.0))
        self.scale_res_scale2 = nn.Parameter(torch.tensor(1.0))

    def multi_scale_split(self, x):
        B, C, H, W = x.shape
        residual = x

        # 多尺度残差
        scale_res_scale1 = torch.clamp(self.scale_res_scale1, 0.0, 1.0)
        scale_res_scale2 = torch.clamp(self.scale_res_scale2, 0.0, 1.0)
        scale1 = self.scale1_conv(x) + scale_res_scale1 * residual
        scale2 = self.scale2_conv(x) + scale_res_scale2 * residual

        def flatten_embed(feat):
            B, C, Hs, Ws = feat.shape
            flat = feat.view(B, C, Hs * Ws).permute(0, 2, 1)
            embed = self.linear_embed(flat)
            return embed, Hs, Ws

        scale1_embed, H1, W1 = flatten_embed(scale1)
        scale2_embed, H2, W2 = flatten_embed(scale2)
        return scale1, scale1_embed, H1, W1, scale2, scale2_embed, H2, W2

    def transformer_gcn_post(self, x):
        B, N, C = x.shape

        x_pre, attn_weights = self.attn_transformer_layer(x)
        cls_attn, top_idx, _, attention_map = self.part_selector(attn_weights)
        top_k = top_idx.shape[1]

        x_top = torch.gather(x_pre, 1, top_idx.unsqueeze(-1).expand(-1, -1, C))
        coord_feat, anchor_coord, adj, anchor_idx, adj_top_k = self.adj_builder(attention_map)
        adj = adj[:, :top_k, :top_k]
        coord_feat_top = coord_feat

        x_gcn = self.gcn(coord_feat_top, adj)
        x_post = self.post_gcn_transformer(x_gcn)

        x_out = torch.zeros_like(x_pre, dtype=x_post.dtype, device=x_pre.device)
        top_idx = top_idx.long()
        x_out.scatter_(1, top_idx.unsqueeze(-1).expand(-1, -1, C), x_post)
        out = x_out + x_pre  # 最终残差
        return out

    def forward(self, x):
        global_residual = x
        scale1_feat, scale1_embed, H1, W1, scale2_feat, scale2_embed, H2, W2 = self.multi_scale_split(x)

        scale1_inter, scale2_inter = self.cvim(scale1_feat, scale2_feat)

        B, C = x.shape[0], x.shape[1]
        scale1_inter_embed = self.linear_embed(scale1_inter.view(B, C, H1 * W1).permute(0, 2, 1))
        scale2_inter_embed = self.linear_embed(scale2_inter.view(B, C, H2 * W2).permute(0, 2, 1))

        scale1_final = self.transformer_gcn_post(scale1_inter_embed)
        scale2_final = self.transformer_gcn_post(scale2_inter_embed)

        global_feat = self.cross_sim(scale1_final, scale2_final)
        return global_feat


# 完整模型
class FeatureGCNTransformer(nn.Module):
    def __init__(self, num_classes=50, hidden_dim=256, window_size=4, num_heads=2, dropout_rate=0.1):
        super().__init__()

        # 核心修改：替换为MobileNetV3-Large
        # 加载预训练的MobileNetV3-Large，提取倒数第二层特征
        mobilenet = mobilenet_v3_large(pretrained=False)
        # 获取MobileNetV3的特征提取部分（去掉分类头）
        self.backbone = IntermediateLayerGetter(
            mobilenet,
            return_layers={'features': 'feat'}  # 提取features层输出
        )

        self.channel_adapter = nn.Sequential(
            nn.Conv2d(960, hidden_dim, 1, 1, 0),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((56, 56))  # 调整空间维度匹配原有骨干输出
        )

        # 残差投影
        self.mobilenet_res_proj = nn.Sequential(
            nn.Conv2d(16, hidden_dim, 1, 1, 0),
            nn.BatchNorm2d(hidden_dim)
        )

        # 原有模块保持不变
        self.structure_att = DeformableInteractiveAttention(in_channels=hidden_dim, distortionmode=True)
        self.window_att = WindowAttentionLocalEnhancement(hidden_dim=hidden_dim, window_size=window_size)
        self.gcn_transformer = GCNTransformerBranch(
            hidden_dim=hidden_dim, num_heads=num_heads, dropout_rate=dropout_rate
        )

        self.fusion = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fusion_residual = nn.Linear(hidden_dim, hidden_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),  # 分类前归一化
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        self.criterion = nn.CrossEntropyLoss()

        # 最终融合残差缩放
        self.final_res_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, labels=None):
        # 1. MobileNetV3骨干特征提取
        mobilenet_feat = self.backbone(x)['feat']
        cnn_feat = self.channel_adapter(mobilenet_feat)  # (B, 256, 56, 56)

        # 提取MobileNetV3初始层特征做残差
        # 手动提取初始层特征
        x_initial = x
        for i, (name, layer) in enumerate(self.backbone.named_modules()):
            if name == 'features.0':  # MobileNetV3第一个卷积层
                x_initial = layer(x_initial)
            elif name == 'features.1':  # 第一个BN+激活
                x_initial = layer(x_initial)
                break
        cnn_feat_res = self.mobilenet_res_proj(x_initial)
        # 调整空间维度匹配
        cnn_feat_res = F.interpolate(cnn_feat_res, size=cnn_feat.shape[2:], mode='bilinear', align_corners=True)
        cnn_feat = cnn_feat + cnn_feat_res

        # 2. 结构感知注意力
        structure_feat = self.structure_att(cnn_feat)

        # 3. 窗口注意力
        local_feat = self.window_att(structure_feat)

        # 4. GCN-Transformer
        global_feat = self.gcn_transformer(structure_feat)

        # 5. 特征融合
        local_pool = torch.mean(local_feat, dim=[2, 3])
        residual = self.fusion_residual(local_pool)
        # 限制最终融合缩放
        final_res_scale = torch.clamp(self.final_res_scale, 0.0, 1.0)
        fused = self.fusion(torch.cat([local_pool, global_feat], dim=1))
        fused = fused + final_res_scale * residual

        # 6. 分类
        logits = self.classifier(fused)
        logits = torch.clamp(logits, -100.0, 100.0)
        preds = F.softmax(logits, dim=-1)

        if labels is not None:
            loss = self.criterion(logits, labels)
            return loss, preds
        return preds