import os
import argparse
import time
import torch
from torch import nn
from tqdm import tqdm
from einops import rearrange
import numpy as np

from AE_net import AutoEncoders
from evaluation import clustering
from model import UNet,DDPM
#from model2 import DDPM
from load_data import load_data, get_mask
from datasets import get_data

def run_pretrain(args):
    print("\n🚀 Running Pretrain...")
    device = f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu'

    # 读取原始数据
    X_list, labels= load_data(args.dataname)
    num_views = len(X_list)
    view_dims = [x.shape[1] for x in X_list]
    num_samples = X_list[0].shape[0]

    # 创建缺失 mask（0/1 矩阵，每个视图对应一个 mask）
    mask = get_mask(num_views, num_samples, args.missing_rate)
    mask_list = [torch.tensor(mask[:, v], dtype=torch.float32) for v in range(num_views)]

    # 转换数据为 tensor
    X_list = [torch.tensor(x, dtype=torch.float32) for x in X_list]

    # 创建 mask-aware AE
    model = AutoEncoders(num_views, view_dims, args.latent_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # 将数据搬到 device
    X_list = [x.to(device) for x in X_list]
    mask_list = [m.to(device) for m in mask_list]

    # 训练 AE
    epochs = 200
    para_recon = 1.0  # 可以根据需要调整
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        xr_spec, z_spec, xs_spec = model(X_list, mask_list)

        # 重构损失
        loss_spec_list = [criterion(xr_spec[v], xs_spec[v]) for v in range(num_views)]
        loss_spec = sum(loss_spec_list)
        loss_total = loss_spec

        loss_total.backward()
        optimizer.step()

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss_total.item():.6f}")

    # AE 训练完成后，生成每个视图的 latent
    model.eval()
    with torch.no_grad():
        _, z_spec, _ = model(X_list, mask_list)

    # 返回 latent tensor（每个视图）+ mask + 视图数 + 维度
    fea_emb_tensor = [z.cpu() for z in z_spec]  # list of [N, Dz]
    return fea_emb_tensor, mask, num_views, labels

# ========== 训练扩散模型 ==========
def run_train_ddpm(args, fea_emb, mask, num_views):
    """
    为每个视图训练 DDPM，并返回训练好的模型列表。
    """
    print("\n🎨 Training DDPM for each view...")
    device = f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu'

    n_epoch = args.epoch_num
    n_T = 1000
    lrate = 1e-4
    betas = (1e-6, 2e-2)
    drop_prob = args.drop_prob
    n_feat = 64

    ddpm_models = []

    for view in range(num_views):
        print(f"\n======== Training DDPM for View {view} ========")

        train_dataloader, test_dataloader, configs = get_data(fea_emb, mask, view)

        ddpm = DDPM(
            nn_model=UNet(in_channels=1,n_feat=n_feat,feature_dim=configs['dim_c'],arch=configs['arch']),
            #nn_model=DiT(input_dim=128, hidden_size=128, depth=4, num_heads=8),
            betas=betas,
            n_T=n_T,
            device=device,
            drop_prob=drop_prob
        ).to(device)

        optim = torch.optim.Adam(ddpm.parameters(), lr=lrate)

        epoch_bar = tqdm(range(n_epoch), desc=f"Training View {view}", ncols=100)
        for ep in epoch_bar:
            ddpm.train()
            loss_ema = None

            for x, c in train_dataloader:
                optim.zero_grad()
                x = x.to(device)
                c = rearrange(c.to(device), 'n i d -> n d i')
                loss = ddpm(x, c)
                loss.backward()
                cur = loss.sum().item()
                loss_ema = cur if loss_ema is None else (0.95 * loss_ema + 0.05 * cur)
                optim.step()

            epoch_bar.set_postfix(loss=f"{loss_ema:.4f}")

        ddpm_models.append(ddpm)

    return ddpm_models

# ========== 测试 & 恢复 latent ==========
def run_test_and_recover(args, fea_emb, mask, num_views, ddpm_models):
    print("\n🔍 Testing & Recovering latents...")
    device = f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu'
    all_latents = []

    for view in range(num_views):
        print(f"\n🔁 Recovering view {view}...")

        ddpm = ddpm_models[view]
        ddpm.eval()

        # 获取 configs（仍然要调用 get_data）
        _, test_dataloader, configs = get_data(fea_emb, mask, view)

        latent_v = torch.tensor(fea_emb[view], dtype=torch.float32, device=device)
        missing_idx = torch.tensor(mask[:, view] == 0, dtype=torch.bool, device=device)

        recovered_latents = []
        with torch.no_grad():
            for x, c in tqdm(test_dataloader, desc=f"Recovering View {view}"):
                c = rearrange(c.to(device), 'n i d -> n d i')
                x_rec = ddpm.ddpm_sample(
                    c=c,
                    n_sample=1,
                    size=[1, configs['dim_x']],
                    device=device,
                    guide_w=1.0
                )
                recovered_latents.append(x_rec)

        recovered_latents = torch.cat(recovered_latents, dim=0).squeeze(1)
        latent_v[missing_idx] = recovered_latents
        all_latents.append(latent_v.detach().cpu())

    return all_latents


# ========== 聚类评估 ==========
def run_evaluate(args, all_latents, labels):
    """
    使用 evaluation.py 中的 clustering() 完成聚类并返回 ACC / NMI / PUR
    """
    print("\nRunning Evaluation...")
    dataname = args.dataname
    true_labels = labels

    # 2. 把所有视图的 latent 拼在一起（evaluation2 中的 x_final_concat）
    fused_latent = np.concatenate([z.numpy() for z in all_latents], axis=1)   # [N, sum(Dz)]

    # 3. 调用 evaluation2.clustering() 得到指标
    #    clustering() 会内部做 KMeans + Hungarian 匹配 + 计算 ACC/NMI/PUR/...
    ret = clustering([fused_latent], true_labels)   # x_list 必须是 list

    # 4. 取出我们关心的三个指标
    scores = ret['kmeans']
    acc   = scores['accuracy']      # 对应 ACC
    nmi   = scores['NMI']
    pur   = scores['PUR']

    print(f'Evaluation Results -> ACC:{acc:.4f}  NMI:{nmi:.4f}  PUR:{pur:.4f}')

    # 5. 写入日志（保持原来的写法，只是改成追加模式）
    os.makedirs("results_log", exist_ok=True)
    log_path = os.path.join("results_log", f"{dataname}_metrics.log")
    cur_time = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a") as f:
        f.write(f"[{cur_time}] missing_rate={args.missing_rate}, "
                f"latent_dim={args.latent_dim}, "
                f"ACC={acc:.4f}, NMI={nmi:.4f}, PUR={pur:.4f}, "
                f"second ddpm\n")

    print(f"Results saved to {log_path}")

    # 返回字典，方便 run_multiple 统计
    return {"ACC": acc, "NMI": nmi, "PUR": pur}

def run_multiple(args, num_runs=3, save_log=True):
    """
    多次运行主流程，并计算均值 ± 标准差，可选择保存到日志文件。
    ----------
    args: argparse.Namespace，主程序参数
    num_runs: int，运行次数（默认 3 次）
    save_log: bool，是否保存到 log 文件
    """
    all_results = {"ACC": [], "NMI": [], "PUR": []}

    # 日志路径
    log_dir = args.result_log_dir
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(
        log_dir,
        f"{args.dataname}_mr{args.missing_rate}_latent{args.latent_dim}.log"
    )

    # 写入基本信息
    if save_log:
        with open(log_path, "a") as f:
            f.write("\n=============================\n")
            f.write(f"Dataset={args.dataname}, MissingRate={args.missing_rate}, LatentDim={args.latent_dim}\n")

    # 多次运行
    for run_id in range(num_runs):
        print(f"\n===== 🔄 Run {run_id+1}/{num_runs} =====")
        results = main(args)  # main 必须返回 {"ACC": , "NMI": , "PUR": }

        # 保存单次结果
        cur_time = time.strftime("%Y-%m-%d %H:%M:%S")
        if save_log:
            with open(log_path, "a") as f:
                f.write(f"[{cur_time}]: "
                        f"ACC={results['ACC']:.4f}, "
                        f"NMI={results['NMI']:.4f}, "
                        f"PUR={results['PUR']:.4f}\n")

        # 加入统计
        for key in all_results.keys():
            all_results[key].append(results[key])

    # 统计均值和标准差
    print("\n📊 Final Results over runs:")
    summary = {}
    if save_log:
        with open(log_path, "a") as f:
            for key, values in all_results.items():
                mean_val = np.mean(values)
                std_val = np.std(values)
                line = f"{key}: {mean_val:.4f} ± {std_val:.4f}\n"
                print(line.strip())
                f.write(line)
                summary[key] = (mean_val, std_val)
    else:
        for key, values in all_results.items():
            mean_val = np.mean(values)
            std_val = np.std(values)
            print(f"{key}: {mean_val:.4f} ± {std_val:.4f}")
            summary[key] = (mean_val, std_val)

    return summary

# ========== 主入口 ==========
def main(args):
    fea_emb, mask, num_views, labels = run_pretrain(args)
    ddpm_models = run_train_ddpm(args, fea_emb, mask, num_views)
    all_latents = run_test_and_recover(args, fea_emb, mask, num_views, ddpm_models)
    results = run_evaluate(args, all_latents, labels)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--dataname', type=str, default='handwritten-5view')
    #parser.add_argument('--dataname', type=str, default='Caltech101-7')
    #parser.add_argument('--dataname', type=str, default='NH_face')
    #parser.add_argument('--dataname', type=str, default='aloideep3v')
    #parser.add_argument('--dataname', type=str, default='HW')
    #parser.add_argument('--dataname', type=str, default='animal')
    #parser.add_argument('--dataname', type=str, default='Reuters')
    #parser.add_argument('--dataname', type=str, default='Caltech-5V')
    #parser.add_argument('--dataname', type=str, default='Scene_15')
    parser.add_argument('--missing_rate', type=float, default=0.3)
    parser.add_argument('--epoch_num', type=int, default=500)
    parser.add_argument('--latent_dim', type=int, default=128)
    parser.add_argument('--num_runs', type=int, default=2)
    parser.add_argument('--drop_prob', type=float, default=0.1)
    parser.add_argument('--result_log_dir', type=str, default='results_log')
    args = parser.parse_args()
    #main(args)

    # 跑多次并统计结果（可随时取消/注释）
    run_multiple(args, num_runs=args.num_runs, save_log=True)


