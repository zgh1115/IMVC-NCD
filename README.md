# IMVC-NCD: Incomplete Multi-View Clustering via Neighborhood-Conditioned Diffusion

## Abstract

Incomplete multi-view clustering (IMVC) aims to discover shared clustering structures from heterogeneous views when some views are unavailable. Existing generative IMVC methods have made progress, but they often rely on weak cross-view signals and overlook stable neighborhood structures, which can lead to unstable latent recovery under heterogeneous missing-view patterns.

IMVC-NCD addresses this problem with a neighborhood-conditioned diffusion framework for robust latent completion. The method first learns compact view-specific latent representations, then constructs a unified neighborhood-conditioned vector from the available views while encoding missingness states. Guided by this condition, a diffusion model progressively denoises and recovers missing latent representations. The completed multi-view latents are concatenated and clustered with k-means. Experiments on four benchmark datasets demonstrate that IMVC-NCD is effective and robust, especially under high missing-view ratios.

## Model Architecture

![Model Architecture](model.png)

IMVC-NCD contains three main modules:

1. **View-specific latent representation learning**

   Each view is encoded by an independent autoencoder to handle heterogeneous feature spaces. The encoder maps the original view feature dimension `d_v` into a shared latent dimension `d_z`, and the decoder reconstructs the original input. Missing samples are masked during encoding.

   Encoder:

   ```text
   d_v -> 512 -> 512 -> 2048 -> d_z
   ```

   Decoder:

   ```text
   d_z -> 2048 -> 512 -> 512 -> d_v
   ```

2. **Neighborhood-Conditioned Construction (NCC)**

   For each target view, NCC builds a condition from the other available views. If a conditional view is observed, the module aggregates the `k` nearest neighbors in latent space to form a neighborhood prototype. If the view is missing, a zero vector is used to preserve a fixed condition structure. The per-view conditional components are concatenated into a unified condition vector.

3. **Conditional diffusion-based latent completion**

   A view-specific DDPM is trained in the latent space. The denoising network uses a 1-D U-Net with residual convolutional blocks, downsampling and upsampling paths, skip connections, timestep embeddings, and a bottleneck concatenation with the NCC condition. During inference, the DDPM recovers the missing latent representations for each target view. The recovered and observed latent representations from all views are concatenated for k-means clustering.

## Key Contributions

- We propose IMVC-NCD, a neighborhood-conditioned diffusion framework that unifies view-specific latent learning and structure-aware generative recovery for incomplete multi-view clustering.
- We introduce neighborhood-conditioned guidance that aggregates local structures from available views while encoding heterogeneous missingness states, providing reliable conditions for diffusion-based latent completion.
- We perform latent-space generation instead of raw feature reconstruction, producing compact, semantically aligned, and clustering-friendly representations.
- Extensive experiments show that IMVC-NCD consistently outperforms state-of-the-art IMVC methods across different missing ratios and remains robust under severe incomplete-view settings.

## Getting Started

Clone the repository and enter the project directory:

```bash
git clone <your-repository-url>
cd IMVC-NCD1
```

Create an environment:

```bash
conda create -n imvc-ncd python=3.9
conda activate imvc-ncd
```

Install dependencies:

```bash
pip install torch numpy scipy scikit-learn h5py tqdm einops
```

Prepare datasets under:

```text
./datasets/
```

Run IMVC-NCD:

```bash
python main.py --dataname handwritten-5view --missing_rate 0.3 --epoch_num 500 --latent_dim 128 --num_runs 2 --drop_prob 0.1 --device 0
```

The script will:

1. pretrain view-specific autoencoders,
2. construct incomplete-view masks,
3. train one DDPM for each view,
4. recover missing latent representations,
5. concatenate completed latent representations,
6. evaluate clustering performance with ACC, NMI, and PUR.

Results are saved to:

```text
./results_log/
```

## Datasets

The experiments use four benchmark multi-view datasets:

| Dataset | Samples | Views | Classes | Feature dimensions |
| --- | ---: | ---: | ---: | --- |
| HandWritten | 2,000 | 5 | 10 | 76 / 216 / 64 / 240 / 47 |
| Scene-15 | 4,485 | 3 | 15 | 20 / 50 / 59 |
| Fashion | 10,000 | 3 | 10 | 784 / 784 / 784 |
| Aloi_deep | 10,800 | 3 | 100 | 2048 / 4096 / 2048 |

Place each dataset as a `.mat` file in `./datasets/`. The current loader supports:

- common multi-view `.mat` files where features are stored in `X`,
- `Fashion` with views stored as `X1`, `X2`, and `X3`,
- `Caltech-5V` with views stored as `X1`, `X2`, `X3`, `X4`, and `X5`,
- labels stored in `Y`, `gt`, or `truth`.

The default running dataset in `main.py` is:

```text
handwritten-5view
```

Other dataset names used by the code include:

```text
Fashion
Scene_15
aloideep3v
Caltech-5V
Caltech101-7
NH_face
animal
Reuters
```

## Configuration

Command-line arguments in `main.py`:

| Argument | Type | Default | Description |
| --- | --- | ---: | --- |
| `--device` | int | `0` | CUDA device index. CPU is used automatically if CUDA is unavailable. |
| `--dataname` | str | `handwritten-5view` | Dataset name, corresponding to `./datasets/<dataname>.mat`. |
| `--missing_rate` | float | `0.3` | Missing-view ratio used to construct incomplete multi-view inputs. |
| `--epoch_num` | int | `500` | Number of DDPM training epochs for each view. |
| `--latent_dim` | int | `128` | Latent dimension of each view-specific autoencoder. |
| `--num_runs` | int | `2` | Number of repeated runs for reporting mean and standard deviation. |
| `--drop_prob` | float | `0.1` | Conditional dropout probability for classifier-free guidance. |
| `--result_log_dir` | str | `results_log` | Directory for saving metric logs. |

Important fixed settings in the current implementation:

| Setting | Value |
| --- | --- |
| Autoencoder pretraining epochs | `200` |
| Optimizer | Adam |
| Learning rate | `1e-4` |
| Diffusion steps | `1000` |
| Noise schedule | linear beta from `1e-6` to `2e-2` |
| DDPM batch size | `512` |
| NCC neighbor size | `k = 5` |
| Inference guidance scale | `1.0` |
| Evaluation metrics | ACC, NMI, PUR |

Example configurations:

```bash
python main.py --dataname handwritten-5view --missing_rate 0.3
python main.py --dataname Scene_15 --missing_rate 0.5 --epoch_num 500
python main.py --dataname Fashion --missing_rate 0.7 --latent_dim 128
python main.py --dataname aloideep3v --missing_rate 0.5 --num_runs 3
```

## Authors

- Qian Guo
- Gaohui Zuo
- Bingbing Jiang
- Guangrui Fan
- Zhihua Cui
- Xinyan Liang
- Jianjian Ding

Corresponding author: Xinyan Liang, `liangxinyan48@163.com`
