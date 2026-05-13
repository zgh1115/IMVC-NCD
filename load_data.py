import random
import h5py
import scipy.io as sio
import numpy as np
from sklearn.preprocessing import normalize, MinMaxScaler, StandardScaler

DATASET_DIR = "./datasets"

def load_data(data_name):
    path = f"{DATASET_DIR}/{data_name}.mat"
    special_datasets = {
        'Fashion': ['X1', 'X2', 'X3'],
        'Caltech-5V': ['X1', 'X2', 'X3', 'X4', 'X5']
    }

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