from torch.utils.data import DataLoader, TensorDataset
from einops import rearrange

import torch
import torch.nn.functional as F

def knn_aggregate(latent, k=5, ref_latent=None):

    N, _, D = latent.shape
    x = latent.squeeze(1)  # [N, D]

    if ref_latent is None:
        ref_latent = latent
    ref_x = ref_latent.squeeze(1)  # [M, D]

    dist = torch.cdist(x, ref_x, p=2)

    sim = -dist

    topk = torch.topk(sim, k=min(k, ref_x.shape[0]), dim=-1)
    indices = topk.indices  # [N, k]

    neighbors = ref_x[indices]  # [N, k, D]
    agg = neighbors.mean(dim=1)  # [N, D]

    return agg.unsqueeze(1)  # [N, 1, D]



def get_data(latents, mask, view=0):
    """
    多视图数据加载器 + 邻居聚合条件（安全版）
    - latents: list，每个元素 [N, D_v]
    - mask: numpy/tensor [N, V]，1=有，0=缺失
    - view: 目标视图索引
    """
    mask = torch.tensor(mask).int()
    num_views = mask.shape[1]

    all_latents = []
    for latent in latents:
        latent = rearrange(latent, '(n i) d -> n i d', i=1).float()
        all_latents.append(latent)

    # 目标视图
    x_all = all_latents[view]
    ind_train = (mask[:, view] == 1).nonzero().flatten()
    ind_test = (mask[:, view] == 0).nonzero().flatten()

    x_train = x_all[ind_train]
    x_test = x_all[ind_test]


    # 构造训练条件向量
    c_train_list = []
    for i in range(num_views):
        if i != view:
            latent_i = all_latents[i][ind_train]
            m_i = mask[ind_train, i].view(-1, 1, 1)
            valid_idx = (m_i.squeeze() == 1).nonzero().flatten()
            agg_train = torch.zeros_like(latent_i)
            if len(valid_idx) > 0:
                latent_valid = latent_i[valid_idx]
                agg_valid = knn_aggregate(latent_valid, ref_latent=latent_valid)
                agg_train[valid_idx] = agg_valid
            c_train_list.append(agg_train)
    c_train = torch.cat(c_train_list, dim=-1) if c_train_list else None

    # 构造测试条件向量
    c_test_list = []
    for i in range(num_views):
        if i != view:
            latent_test_i = all_latents[i][ind_test]
            m_i = mask[ind_test, i].view(-1, 1, 1)
            valid_idx = (m_i.squeeze() == 1).nonzero().flatten()
            agg_test = torch.zeros_like(latent_test_i)
            if len(valid_idx) > 0 and len(ind_train) > 0:
                latent_valid_test = latent_test_i[valid_idx]
                agg_valid = knn_aggregate(latent_valid_test, ref_latent=latent_valid_test)
                agg_test[valid_idx] = agg_valid
            c_test_list.append(agg_test)
    c_test = torch.cat(c_test_list, dim=-1) if c_test_list else None

    train_set = TensorDataset(x_train, c_train)
    test_set = TensorDataset(x_test, c_test)
    train_loader = DataLoader(train_set, batch_size=512, shuffle=True, num_workers=2, pin_memory=True,
                              persistent_workers=True)
    test_loader = DataLoader(test_set, batch_size=512, shuffle=False, num_workers=2, pin_memory=True,
                             persistent_workers=True)

    configs = {
        'dim_x': x_train.shape[-1],
        'dim_c': c_train.shape[-1] if c_train is not None else 0,
        'arch': [2, 2, 4, 8]
    }

    return train_loader, test_loader, configs

