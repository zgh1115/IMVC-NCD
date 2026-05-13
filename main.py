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

    X_list, labels= load_data(args.dataname)
    num_views = len(X_list)
    view_dims = [x.shape[1] for x in X_list]
    num_samples = X_list[0].shape[0]

    mask = get_mask(num_views, num_samples, args.missing_rate)
    mask_list = [torch.tensor(mask[:, v], dtype=torch.float32) for v in range(num_views)]

    X_list = [torch.tensor(x, dtype=torch.float32) for x in X_list]

    model = AutoEncoders(num_views, view_dims, args.latent_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    X_list = [x.to(device) for x in X_list]
    mask_list = [m.to(device) for m in mask_list]

    epochs = 200
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        xr_spec, z_spec, xs_spec = model(X_list, mask_list)

        loss_spec_list = [criterion(xr_spec[v], xs_spec[v]) for v in range(num_views)]
        loss_spec = sum(loss_spec_list)
        loss_total = loss_spec

        loss_total.backward()
        optimizer.step()

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss_total.item():.6f}")

    model.eval()
    with torch.no_grad():
        _, z_spec, _ = model(X_list, mask_list)

    fea_emb_tensor = [z.cpu() for z in z_spec]  # list of [N, Dz]
    return fea_emb_tensor, mask, num_views, labels

def run_train_ddpm(args, fea_emb, mask, num_views):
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

def run_test_and_recover(args, fea_emb, mask, num_views, ddpm_models):
    print("\n🔍 Testing & Recovering latents...")
    device = f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu'
    all_latents = []

    for view in range(num_views):
        print(f"\n🔁 Recovering view {view}...")

        ddpm = ddpm_models[view]
        ddpm.eval()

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

def run_evaluate(args, all_latents, labels):

    print("\nRunning Evaluation...")
    dataname = args.dataname
    true_labels = labels

    fused_latent = np.concatenate([z.numpy() for z in all_latents], axis=1)   # [N, sum(Dz)]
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


