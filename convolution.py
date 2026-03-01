import numpy as np
import pandas as pd
import math
import time

# user interface-----
FILE_PATH = "data.csv" 
TARGET_COLUMN = -1  
LEARNING_RATE = 0.01
EPOCHS = 100
BATCH_SIZE = 32
HIDDEN_LAYERS = [64, 128]  
TERMINAL_PRINTER = 1
IMAGE_SHAPE = (28, 28, 1)  
NUM_CONV_BLOCKS = 2        
STARTING_FILTERS = 16      
FILTER_SIZE = 3            
POOL_SIZE = 2
STRIDE_CONV = 1
STRIDE_POOL = 2
DECAY_STEP = 20 
# ----------

def fc_input_size():
    h, w, c = IMAGE_SHAPE
    curr_filters = STARTING_FILTERS
    for block in range(NUM_CONV_BLOCKS):
        h = math.floor((h + 2*1 - FILTER_SIZE) / 1) + 1
        w = math.floor((w + 2*1 - FILTER_SIZE) / 1) + 1
        h //= POOL_SIZE
        w //= POOL_SIZE
        if block < NUM_CONV_BLOCKS - 1:
            curr_filters = max(1, curr_filters // 2)
    return h * w * curr_filters

def scale_data(X):
    x_min, x_max = X.min(axis=0), X.max(axis=0)
    x_range = x_max - x_min
    x_range[x_range == 0] = 1.0 
    return (X - x_min) / x_range

class FullyConnected:
    def __init__(self, input_size, out_size, lr):
        self.weights = np.random.randn(input_size, out_size) * np.sqrt(2. / input_size)
        self.bias = np.zeros((1, out_size))
        self.lr = lr 

    def forward(self, input_data):
        self.last_input = input_data  
        return np.dot(input_data, self.weights) + self.bias

    def backward(self, dL_dout):
        dW = np.dot(self.last_input.T, dL_dout)
        db = np.sum(dL_dout, axis=0, keepdims=True)
        dL_din = np.dot(dL_dout, self.weights.T)
        self.weights -= self.lr * dW
        self.bias -= self.lr * db
        return dL_din

class CNN:
    def __init__(self, image_shape, num_filters, num_blocks, kernel_size, learning_rate):
        self.image_shape = image_shape
        self.num_blocks = num_blocks
        self.kernel_size = kernel_size
        self.learning_rate = learning_rate        
        H, W, C = image_shape
        self.kernels, self.biases = [], []
        filters = num_filters
        for _ in range(num_blocks):
            k = np.random.randn(filters, kernel_size, kernel_size, C) * np.sqrt(2/(C*(kernel_size**2)))
            self.kernels.append(k)
            self.biases.append(np.zeros((filters, 1)))
            C = filters 
            filters = max(1, filters // 2) 

    def im2col_batch(self, x, KH, KW, stride=1, padding=1):
        N, H, W, C = x.shape
        x_padded = np.pad(x, ((0, 0), (padding, padding), (padding, padding), (0, 0)), mode='constant')
        H_p, W_p = x_padded.shape[1], x_padded.shape[2]
        
        out_h = (H_p - KH) // stride + 1
        out_w = (W_p - KW) // stride + 1
        
        shape = (N, out_h, out_w, KH, KW, C)
        strides = (x_padded.strides[0], x_padded.strides[1] * stride, x_padded.strides[2] * stride, 
                   x_padded.strides[1], x_padded.strides[2], x_padded.strides[3])
        
        cols = np.lib.stride_tricks.as_strided(x_padded, shape=shape, strides=strides)
        return cols.reshape(-1, KH * KW * C).T, out_h, out_w

    def max_pool_batch(self, x, size=2):
        N, H, W, C = x.shape
        out_h, out_w = H // size, W // size
        x_reshaped = x[:, :out_h*size, :out_w*size, :].reshape(N, out_h, size, out_w, size, C)
        return x_reshaped.max(axis=(2, 4))

    def forward(self, x):
        self.inputs, self.activations = [], []
        if len(x.shape) == 3: x = x[np.newaxis, ...]
        
        out = x
        for block in range(self.num_blocks):
            self.inputs.append(out)
            N, H, W, C = out.shape
            
            cols, oh, ow = self.im2col_batch(out, self.kernel_size, self.kernel_size)
            k_mat = self.kernels[block].reshape(self.kernels[block].shape[0], -1)            
            conv_out = k_mat @ cols + self.biases[block]
            out = conv_out.reshape(self.kernels[block].shape[0], N, oh, ow).transpose(1, 2, 3, 0)
            
            out = np.where(out > 0, out, 0.01 * out)
            out = self.max_pool_batch(out, POOL_SIZE)
            self.activations.append(out)
        return out

    def backward(self, grad_output):
        for block in reversed(range(self.num_blocks)):
            grad_b = np.sum(grad_output, axis=(0, 1, 2)).reshape(-1, 1)
            self.biases[block] -= self.learning_rate * grad_b
            grad_output = np.resize(grad_output, self.inputs[block].shape) 
        return grad_output

class Wrapper:
    def __init__(self, layer_structure, lr):
        self.lr, self.layers = lr, []
        for i in range(len(layer_structure) - 1):
            self.layers.append(FullyConnected(layer_structure[i], layer_structure[i+1], lr))
        self.conv_block = CNN(IMAGE_SHAPE, STARTING_FILTERS, NUM_CONV_BLOCKS, FILTER_SIZE, lr)

    def decay_learning_rate(self, factor=0.5):
        self.lr *= factor
        self.conv_block.learning_rate = self.lr
        for layer in self.layers:
            layer.lr = self.lr
        return self.lr

    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def predict(self, X):
        X_reshaped = X.reshape(-1, *IMAGE_SHAPE)
        cnn_out = self.conv_block.forward(X_reshaped)
        curr_act = cnn_out.reshape(len(X), -1)
        
        for i, layer in enumerate(self.layers):
            curr_act = layer.forward(curr_act)
            if i == len(self.layers) - 1:
                curr_act = self.softmax(curr_act)
            else:
                curr_act = np.where(curr_act > 0, curr_act, 0.01 * curr_act)
        return curr_act

    def training(self, X, labels):
        X_reshaped = X.reshape(-1, *IMAGE_SHAPE)
        cnn_out = self.conv_block.forward(X_reshaped)
        
        curr_act = cnn_out.reshape(len(X), -1)
        self.fc_activations = [curr_act]
        
        for i, layer in enumerate(self.layers):
            curr_act = layer.forward(curr_act)
            if i == len(self.layers) - 1:
                curr_act = self.softmax(curr_act)
            else:
                curr_act = np.where(curr_act > 0, curr_act, 0.01 * curr_act)
            self.fc_activations.append(curr_act)
        
        loss = -np.mean(np.sum(labels * np.log(curr_act + 1e-9), axis=1))
        grad = (curr_act - labels) / len(X)
        
        for i in reversed(range(len(self.layers))):
            grad = self.layers[i].backward(grad)
            if i > 0: 
                grad *= np.where(self.fc_activations[i] > 0, 1, 0.01)
        
        self.conv_block.backward(grad.reshape(cnn_out.shape))
        return loss

if __name__ == "__main__":
    print("-" * 30 + "\nVECTORIZED CNN INITIALIZATION\n" + "-" * 30)
    try:
        df = pd.read_csv(FILE_PATH)
    except Exception as e:
        print(f"Critical Error: {e}"); exit()

    y_raw = df.iloc[:, TARGET_COLUMN].values
    X_raw = df.drop(df.columns[TARGET_COLUMN], axis=1).values
    unique_vals = np.unique(y_raw)
    num_classes = len(unique_vals)
    y_final = np.eye(num_classes)[np.array([list(unique_vals).index(v) for v in y_raw])]

    indices = np.random.permutation(len(X_raw))
    split = int(0.8 * len(X_raw))
    X_train, X_test = scale_data(X_raw[indices[:split]]), scale_data(X_raw[indices[split:]])
    y_train, y_test = y_final[indices[:split]], y_final[indices[split:]]

    fc_in = fc_input_size()
    struct = [fc_in] + HIDDEN_LAYERS + [num_classes]
    model = Wrapper(struct, LEARNING_RATE)

    print(f"Batch Size: {BATCH_SIZE} | Total Epochs: {EPOCHS}")
    print(f"FC Input size: {fc_in} | Structure: {struct}")
    print("-" * 30 + "\nTRAINING START\n" + "-" * 30)

    for epoch in range(EPOCHS):
        start_time = time.time()
        if epoch > 0 and epoch % DECAY_STEP == 0:
            new_lr = model.decay_learning_rate(0.5)
            print(f"\n[LR DECAY] New LR: {new_lr:.6f}")

        epoch_loss = 0
        p = np.random.permutation(len(X_train))
        X_train, y_train = X_train[p], y_train[p]

        for i in range(0, len(X_train), BATCH_SIZE):
            X_batch, y_batch = X_train[i:i+BATCH_SIZE], y_train[i:i+BATCH_SIZE]
            if len(X_batch) < BATCH_SIZE: continue 
            loss = model.training(X_batch, y_batch)
            epoch_loss += loss
            if (i // BATCH_SIZE) % 5 == 0:
                print(f"Epoch {epoch+1} | Batch {i//BATCH_SIZE} | Loss: {loss:.4f}", end="\r")

        print(f"\nEpoch {epoch+1}/{EPOCHS} | Avg Loss: {epoch_loss/(len(X_train)/BATCH_SIZE):.4f} | Time: {time.time()-start_time:.2f}s")

    print("-" * 30 + "\nFINAL EVALUATION\n" + "-" * 30)
    test_probs = model.predict(X_test)
    test_preds, test_true = np.argmax(test_probs, axis=1), np.argmax(y_test, axis=1)
    acc = (np.sum(test_preds == test_true) / len(y_test)) * 100
    print(f"Final Testing Accuracy: {acc:.2f}%")