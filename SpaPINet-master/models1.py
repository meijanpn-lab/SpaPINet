import os
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

from layers1 import GraphConvolution
import torch
from torch.nn.parameter import Parameter

EPS = 1e-15


def fix_seed(seed):
    import random
    import torch
    from torch.backends import cudnn
    # 种子为366
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True, warn_only=True)


class decoder(torch.nn.Module):
    def __init__(self, nfeat, nhid1, nhid2):
        super(decoder, self).__init__()
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(nhid2, nhid1),
            torch.nn.BatchNorm1d(nhid1),
            torch.nn.ReLU()
        )
        self.pi = torch.nn.Linear(nhid1, nfeat)
        self.disp = torch.nn.Linear(nhid1, nfeat)
        self.mean = torch.nn.Linear(nhid1, nfeat)
        self.DispAct = lambda x: torch.clamp(F.softplus(x), 1e-4, 1e4)
        self.MeanAct = lambda x: torch.clamp(torch.exp(x), 1e-5, 1e6)
        # 添加小的正则化项
        self.eps = 1e-8

    def forward(self, emb):
        x = self.decoder(emb)
        pi = torch.sigmoid(self.pi(x))
        disp = self.DispAct(self.disp(x))
        mean = self.MeanAct(self.mean(x))
        # 在计算中避免除零
        # disp = torch.clamp(disp, min=self.eps)  # 确保disp > 0
        # mean = torch.clamp(mean, min=self.eps)  # 确保mean > 0
        return [pi, disp, mean]


class Attention(nn.Module):
    def __init__(self, in_size, hidden_size=16):
        super(Attention, self).__init__()

        self.project = nn.Sequential(
            nn.Linear(in_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1, bias=False)
        )

    def forward(self, z):
        w = self.project(z)
        beta = torch.softmax(w, dim=1)
        return (beta * z).sum(1), beta


class GCN(nn.Module):
    def __init__(self, input_dim, hidden_dim1, hidden_dim2, output_dim, dropout):
        super(GCN, self).__init__()
        self.gc1 = GraphConvolution(input_dim, hidden_dim1)
        self.gc2 = GraphConvolution(hidden_dim1, hidden_dim2)
        self.gc3 = GraphConvolution(hidden_dim2, output_dim)
        self.dropout = dropout

    def forward(self, x, adj):
        x = F.relu(self.gc1(x, adj))
        # x = nn.PReLU()(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(self.gc2(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.gc3(x, adj)
        return x


class SpaPINet(nn.Module):
    def __init__(self, nfeat, nhid_1, nhid0, nhid1, nhid2, class_num, dropout, v=1):
        super(SpaPINet, self).__init__()

        self.gc_f_1 = GraphConvolution(nfeat, nhid_1)
        self.gc_f0 = GraphConvolution(nhid_1, nhid0)
        self.gc_f1 = GraphConvolution(nhid0, nhid1)
        self.gc_f2 = GraphConvolution(nhid1, nhid2)
        self.gc_fz = GraphConvolution(nhid2, class_num)

        self.gc_s_1 = GraphConvolution(nfeat, nhid_1)
        self.gc_s0 = GraphConvolution(nhid_1, nhid0)
        self.gc_s1 = GraphConvolution(nhid0, nhid1)
        self.gc_s2 = GraphConvolution(nhid1, nhid2)
        self.gc_sz = GraphConvolution(nhid2, class_num)

        self.ZINB = decoder(nfeat, nhid1, nhid2)
        self.dropout = dropout

        # Multi-scale Fusion
        self.att_1 = Attention(nhid_1)
        self.att0 = Attention(nhid0)
        self.att1 = Attention(nhid1)
        self.att2 = Attention(nhid2)

        self.register_buffer('ita_', torch.log(torch.tensor(9.0)))

        self.num_layers = 3
        self.MLP = nn.Sequential(
            nn.Linear(nhid2, nhid2))

        # cluster layer
        self.cluster_layer = Parameter(torch.Tensor(class_num, nhid2))
        torch.nn.init.xavier_normal_(self.cluster_layer.data)

        # t-student distribution degree
        self.v = v

    def forward(self, x, sadj, fadj):
        device = x.device
        dtype = x.dtype

        # 门控系数
        l_s = torch.arange(1, self.num_layers + 1, device=device, dtype=dtype)
        # l_array = np.array(l_s)
        beta_l = 1.0 / (1.0 + torch.exp(
            self.ita_ * (l_s - torch.ceil(torch.tensor(self.num_layers / 2.0, device=device)))
        ))

        # Hidden 1
        z1_f = F.relu(self.gc_f_1(x, fadj))
        z1_s = F.relu(self.gc_s_1(x, sadj))
        # 计算相似性
        fs_weights1 = F.cosine_similarity(z1_f, z1_s, dim=1)
        # AT 1
        z1 = torch.stack([z1_f, z1_s], dim=1)
        z1, _ = self.att_1(z1)
        lam_s1 = (1 - beta_l[0]) * fs_weights1
        lam_f1 = (1 - beta_l[0]) * fs_weights1 + beta_l[0]
        lam_s1 = lam_s1.unsqueeze(1)
        lam_f1 = lam_f1.unsqueeze(1)
        # Hidden 2
        z2_f = F.relu(self.gc_f0(lam_f1 * z1 + (1 - lam_f1) * z1_f, fadj))
        z2_s = F.relu(self.gc_s0((1 - lam_s1) * z1 + lam_s1 * z1_s, sadj))
        # 计算相似性
        fs_weights2 = F.cosine_similarity(z2_f, z2_s, dim=1)
        # AT 2
        z2 = torch.stack([z2_f, z2_s], dim=1)
        z2, _ = self.att0(z2)
        lam_s2 = (1 - beta_l[1]) * fs_weights2
        lam_f2 = (1 - beta_l[1]) * fs_weights2 + beta_l[1]
        lam_s2 = lam_s2.unsqueeze(1)
        lam_f2 = lam_f2.unsqueeze(1)
        # Hidden 3
        z3_f = F.relu(self.gc_f1(lam_f2 * z2 + (1 - lam_f2) * z2_f, fadj))
        z3_s = F.relu(self.gc_s1((1 - lam_s2) * z2 + lam_s2 * z2_s, sadj))
        # 计算相似性
        fs_weights3 = F.cosine_similarity(z3_f, z3_s, dim=1)
        # AT 3
        z3 = torch.stack([z3_f, z3_s], dim=1)
        z3, _ = self.att1(z3)
        lam_s3 = (1 - beta_l[2]) * fs_weights3
        lam_f3 = (1 - beta_l[2]) * fs_weights3 + beta_l[2]
        lam_s3 = lam_s3.unsqueeze(1)
        lam_f3 = lam_f3.unsqueeze(1)
        # out embedding
        z4_f = F.relu(self.gc_f2(lam_f3 * z3 + (1 - lam_f3) * z3_f, fadj))
        z4_s = F.relu(self.gc_s2((1 - lam_s3) * z3 + lam_s3 * z3_s, sadj))

        # AT 4
        z4 = torch.stack([z4_f, z4_s], dim=1)
        emb, _ = self.att2(z4)
        emb = self.MLP(emb)

        label_spa = self.gc_sz(z4_s, sadj)
        label_fea = self.gc_fz(z4_f, fadj)

        label_spa = F.softmax(label_spa, dim=1)
        label_fea = F.softmax(label_fea, dim=1)

        q = 1.0 / (1.0 + torch.sum(torch.pow(emb.unsqueeze(1) - self.cluster_layer, 2), 2) / self.v)
        q = q.pow((self.v + 1.0) / 2.0)
        q = (q.t() / torch.sum(q, 1)).t()

        emb1 = z4_s  # Spatial_GCN
        emb2 = z4_f  # Feature_GCN

        [pi, disp, mean] = self.ZINB(emb)
        return emb1, emb2, emb, label_spa, label_fea, q, pi, disp, mean


# t-student distribution target
def target_distribution(q):
    weight = q ** 2 / q.sum(0)
    return (weight.t() / weight.sum(1)).t()


# 结合两种方法的完整函数
def SACL_contrastive_loss_with_ce(h_i, h_j, h, A_s, A_f, A, temperature_f, use_crossentropy=True):
    if temperature_f <= 0:
        raise ValueError("temperature_f must be positive")

    h_i = F.normalize(h_i, p=2, dim=1)
    h_j = F.normalize(h_j, p=2, dim=1)
    h = F.normalize(h, p=2, dim=1)

    g = (h_i * h_j).sum(dim=1).clamp_min(0)
    positive_g = g > 0
    log_g = torch.where(positive_g, g, torch.ones_like(g)).log()
    log_g = log_g.masked_fill(~positive_g, -torch.inf)
    log_weights = 0.5 * (log_g[:, None] + log_g[None, :])
    eye = torch.eye(h_i.shape[0], device=h_i.device, dtype=torch.bool)

    def directional_loss(sim_within, sim_cross, neighbors):

        within = sim_within + log_weights
        positive_within = within.masked_fill(~neighbors, -torch.inf)
        positive_cross = sim_cross.diagonal().unsqueeze(1)

        all_within = within.masked_fill(eye, -torch.inf)
        cross_non_neighbors = sim_cross.masked_fill(neighbors, -torch.inf)

        log_numerator = torch.logsumexp(
            torch.cat((positive_cross, positive_within), dim=1), dim=1
        )
        log_denominator = torch.logsumexp(
            torch.cat((all_within, cross_non_neighbors), dim=1), dim=1
        )
        return (log_denominator - log_numerator).mean()

    fused_within = (h @ h.T) / temperature_f

    def pair_loss(view, adjacency):
        if adjacency.layout != torch.strided:
            adjacency = adjacency.to_dense()
        neighbors = adjacency.to(device=h_i.device, dtype=torch.bool) & ~eye
        view_within = (view @ view.T) / temperature_f
        cross = (view @ h.T) / temperature_f
        return (
                directional_loss(view_within, cross, neighbors)
                + directional_loss(fused_within, cross.T, neighbors)
        )

    return (pair_loss(h_i, A_s) + pair_loss(h_j, A_f)) / 2
