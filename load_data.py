import random
import h5py
import scipy.io as sio
import numpy as np
from sklearn.preprocessing import normalize, MinMaxScaler, StandardScaler


#DATASET_DIR = "/home/zuogaohui_gq/111data"
DATASET_DIR = "./datasets"

def load_data(data_name):
    path = f"{DATASET_DIR}/{data_name}.mat"
    special_datasets = {
        'Fashion': ['X1', 'X2', 'X3'],
        'Caltech-5V': ['X1', 'X2', 'X3', 'X4', 'X5']
    }

    # --- 统一标签处理 ---
    def load_labels(dataname):
        label_path = f"{DATASET_DIR}/{dataname}.mat"
        mat = sio.loadmat(label_path)
        if 'Y' in mat:
            labels = mat['Y']
        elif 'gt' in mat:
            labels = mat['gt']
        else:
            labels = mat['truth']
        labels = labels.flatten()
        return labels - 1 if labels.min() == 1 else labels

    # --- 特殊数据集 ---
    if data_name in special_datasets:
        mat = sio.loadmat(path)
        X = []
        for v in special_datasets[data_name]:
            x = mat[v].astype('float32')
            if data_name == 'Fashion':
                x = x.reshape(10000, -1)
            X.append(MinMaxScaler().fit_transform(x))
        labels = load_labels(data_name)
        print(f"Loaded {len(X)} views from '{data_name}', each with shape: {[x.shape for x in X]}")
        return X, labels

    # --- 通用数据集 ---
    else:
        X, _ = load_matdata(data_name)
        labels = load_labels(data_name)
        return X, labels


def load_matdata(data_name):
    path = f"{DATASET_DIR}/{data_name}.mat"
    mat = sio.loadmat(path)
    X_raw = mat['X'][0]

    if data_name.lower() in ['aloideep3v', 'scene_15']:
        scaler = StandardScaler()
        X_list = [scaler.fit_transform(x.astype('float32')) for x in X_raw]
    else:
        scaler = MinMaxScaler()
        X_list = [scaler.fit_transform(x.astype('float32')) for x in X_raw]

    print(f"Loaded {len(X_list)} views from '{data_name}', each with shape: {[x.shape for x in X_list]}")
    return X_list, None



def add_gaussian_noise(X, noise_std):
    #对多视图数据 X 加高斯噪声

    X_noisy = []
    for x in X:
        noise = np.random.normal(loc=0.0, scale=noise_std, size=x.shape).astype(x.dtype)
        x_noisy = x + noise
        X_noisy.append(x_noisy)
    return X_noisy

def get_mask(V, N, inCP):
    """
    Function to split digit data based on specified criteria.

    Parameters:
        N (int): The total number of items.
        V (int): The number of groups.
        inCP (float): The fraction of items to be excluded initially.
        seed (int): The random seed for reproducibility.

    Returns:
        splitInd (numpy.ndarray): An array indicating the split of data.
    """
    # Initialize the split index matrix
    splitInd = np.ones((N, V), dtype=int)

    # Create a list for random permutations of indices
    indCell = [None] * V

    # Calculate the number of elements to delete
    delNum = int(np.floor(N * inCP))

    # Set the random seed
    random.seed(42)
    np.random.seed(42)

    # Generate random permutations and initialize the splitInd matrix
    for i in range(V):
        indCell[i] = np.random.permutation(N)
        splitInd[indCell[i][:delNum], i] = 0

    # Counter to track the next index to switch to 0 in each group
    counter = np.array([delNum + 1] * V)

    # Resolve cases where a row in splitInd is all zeros
    while True:
        zerosInd = np.where(np.sum(splitInd, axis=1) == 0)[0]
        if zerosInd.size == 0:
            break
        else:
            i = random.randint(0, V - 1)
            splitInd[zerosInd[0], i] = 1
            if counter[i] < N:  # Check to avoid index error
                splitInd[indCell[i][counter[i]], i] = 0
                counter[i] += 1
    return splitInd



if __name__ == '__main__':

    # try:
    #     with h5py.File('./datasets/handwritten-5view_v73.mat', 'r') as f:
    #         print("这是 v7.3，可以用 h5py 读")
    # except OSError:
    #     print("这不是 v7.3，不能直接用 h5py")
    get_mask(5,2000,0.5)