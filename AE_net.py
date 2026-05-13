import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, input_dim, z_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 2048),
            nn.ReLU(),
            nn.Linear(2048, z_dim),
            nn.BatchNorm1d(z_dim),
        )
        self.norm = nn.LayerNorm(z_dim)
        
    def forward(self, x):
        z = self.encoder(x)
        z = self.norm(z)
        return z


class Decoder(nn.Module):
    def __init__(self, input_dim, z_dim):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(z_dim, 2048),
            nn.ReLU(),
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, input_dim)
        )

    def forward(self, z):
        return self.decoder(z)   # 输入 [N, D] → 输出 [N, input_dim]

class AutoEncoders(nn.Module):
    def __init__(self, view_num, view_dims, z_dim):
        super().__init__()
        self.view_num = view_num
        self.encoders = nn.ModuleList([Encoder(view_dims[v], z_dim) for v in range(view_num)])
        self.decoders = nn.ModuleList([Decoder(view_dims[v], z_dim) for v in range(view_num)])

    def forward(self, xs, miss_vecs):
        z_list, xs_spec = [], []


        for v in range(self.view_num):
            mask = miss_vecs[v].view(-1, 1)  # [N, 1]
            valid_input = (xs[v] * mask).float()  # 缺失样本置零
            xs_spec.append(valid_input)
            z = self.encoders[v](valid_input)
            z_list.append(z)


        z_spec = [
            (torch.mul(z_list[v].t(), miss_vecs[v]).t()).float()
            for v in range(self.view_num)
        ]


        xr_spec = []
        for v in range(self.view_num):
            xr = self.decoders[v](z_list[v])
            xr_spec.append(xr)

        return xr_spec, z_spec, xs_spec
