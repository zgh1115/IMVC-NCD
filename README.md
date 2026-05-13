# IMVC-NCD: Incomplete Multi-View Clustering via Neighborhood-Conditioned Diffusion

## Abstract

Incomplete multi-view clustering (IMVC) aims to uncover shared clustering structures from heterogeneous views with partial observations. 
Recently, existing generative IMVC methods have made significant progress in this field; however, they still remain limited in two aspects.
On the one hand, they rely on weak cross-view signals, resulting in unstable latent recovery when facing heterogeneous missing data. On the other hand, they overlook stable cross-view neighborhood structures, leading to weak structural constraint.
To address these limitations, we propose neighborhood-conditioned diffusion for incomplete multi-view clustering (IMVC-NCD), which achieves robust latent completion.
Our method learns compact view-specific latent representations and constructs a unified conditioning vector by aggregating stable local neighborhood structures from available views while encoding heterogeneous missingness states, providing reliable guidance for diffusion-based denoising. With neighborhood-level conditioning, IMVC-NCD produces semantically aligned and view-consistent latent representations that are well suited for clustering, even under high missing-view ratios.
Extensive experiments on four benchmark datasets demonstrate the effectiveness and robustness of our method compared with state-of-the-art IMVC approaches.

## Model Architecture

![Model Architecture](model.png)

## Key Contributions

1. We propose a neighborhood-conditioned diffusion framework that unifies view-specific latent learning and structure-aware generative recovery for IMVC, enabling robust modeling under heterogeneous missing-view patterns.

2. We introduce neighborhood-conditioned guidance that aggregates local structures from available views while encoding heterogeneous missingness states, mitigating the limitations of weak paired correspondences and global latent cues and enabling stable, structure-aware diffusion-based latent completion.

3. Extensive experiments demonstrate that IMVC-NCD consistently outperforms state-of-the-art methods across varying missing ratios, with notably improved robustness under severe incomplete-view settings. 
## Getting Started

Clone the repository and enter the project directory:

```bash
git clone https://github.com/zgh1115/IMVC-NCD.git
cd IMVC-NCD
```

Create an environment:

```bash
conda create -n imvc-ncd python=3.8
conda activate imvc-ncd
```

Install dependencies:

```bash
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install numpy scipy scikit-learn h5py tqdm einops
```

Prepare datasets under:

```text
./datasets/
```

Run IMVC-NCD:

```bash
python main.py --dataname handwritten-5view --missing_rate 0.3 --epoch_num 500 --latent_dim 128 --num_runs 2 --drop_prob 0.1 --device 0
```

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
- labels stored in `Y`, `gt`, or `truth`.

The default running dataset in `main.py` is:

```text
handwritten-5view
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


## Authors

- Qian Guo<sup>*1</sup> - Equal contribution
- Gaohui Zuo<sup>*1</sup> - Equal contribution
- Bingbing Jiang<sup>2</sup>
- Guangrui Fan<sup>3</sup>
- Zhihua Cui<sup>1</sup>
- Xinyan Liang<sup>4</sup> - Corresponding author
- Jianjian Ding<sup>3</sup>

<sup>1</sup>School of Computer Science and Technology, Shanxi Key Laboratory of Big Data Analysis and Parallel Computing, Taiyuan University of Science and Technology, Taiyuan, China  
<sup>2</sup>School of Information Science and Engineering, Hangzhou Normal University, Hangzhou, China  
<sup>3</sup>School of Computer Science and Technology, Taiyuan University of Science and Technology, Taiyuan, China  
<sup>4</sup>Institute of Big Data Science and Industry, Key Laboratory of Evolutionary Science Intelligence of Shanxi Province, Shanxi University, Taiyuan, China

Correspondence to: Xinyan Liang <<liangxinyan48@163.com>>

