import pandas as pd
import numpy as np

# --- User interact ---
FILE_PATH = "data.csv" 
TARGET_COLUMN = -1 
LEARNING_RATE = 0.01
EPOCHS = 100
BATCH_SIZE = 32
HIDDEN_LAYERS = [64, 128] 
TERMINAL_PRINTER = 10
# -----------------------------

def scale_data(X):
    x_min, x_max = X.min(axis=0), X.max(axis=0)
    x_range = x_max - x_min
    x_range[x_range == 0] = 1.0 
    X_scaled = (X - x_min) / x_range
    return X_scaled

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
    
class Wrapper:
    def __init__(self, layer_sizes, lr, mode="classification"):
        self.layers = []
        self.lr = lr
        self.mode = mode
        for i in range(len(layer_sizes) - 1):
            self.layers.append(FullyConnected(layer_sizes[i], layer_sizes[i+1], lr))
            
    def leaky_relu(self, z):
        return np.where(z > 0, z, 0.01 * z)
        
    def leaky_relu_derivative(self, z):
        return np.where(z > 0, 1, 0.01)
        
    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
        
    def training(self, X, labels):
        layer_inputs = []        
        out = X
        for i, layer in enumerate(self.layers):
            z = layer.forward(out)
            layer_inputs.append(z)
            if i < len(self.layers) - 1:
                out = self.leaky_relu(z)
            else:
                out = z if self.mode == "regression" else self.softmax(z)
        
        error = (out - labels) / X.shape[0]
        
        for i in reversed(range(len(self.layers))):
            layer = self.layers[i]
            if i < len(self.layers) - 1:
                error = error * self.leaky_relu_derivative(layer_inputs[i])
            error = layer.backward(error)

    def testing(self, X):
        out = X
        for i, layer in enumerate(self.layers):
            z = layer.forward(out)
            if i < len(self.layers) - 1:
                out = self.leaky_relu(z)
            else:
                out = z if self.mode == "regression" else self.softmax(z)
        return out

if __name__ == "__main__":
    try:
        df = pd.read_csv(FILE_PATH).dropna()
    except FileNotFoundError:
        print(f"Error: {FILE_PATH} not found. Please provide a valid CSV.")
        exit()
    
    if isinstance(TARGET_COLUMN, int):
        target_name = df.columns[TARGET_COLUMN]
        y_raw = df.iloc[:, TARGET_COLUMN].values
        X_raw = df.drop(df.columns[TARGET_COLUMN], axis=1).values
    else:
        target_name = TARGET_COLUMN
        y_raw = df[TARGET_COLUMN].values
        X_raw = df.drop(TARGET_COLUMN, axis=1).values

    unique_vals = np.unique(y_raw)
    # If target is object type OR has very few unique values relative to rows, it's classification
    if df[target_name].dtype == 'object' or len(unique_vals) < (len(y_raw) * 0.05):
        mode = "classification"
        num_outputs = len(unique_vals)
        label_map = {val: i for i, val in enumerate(unique_vals)}
        y_mapped = np.array([label_map[val] for val in y_raw])
        y_final = np.eye(num_outputs)[y_mapped] # One-hot
    else:
        mode = "regression"
        num_outputs = 1
        y_final = y_raw.reshape(-1, 1).astype(float)
        y_mapped = y_final 

    indices = np.random.permutation(len(X_raw))
    train_size = int(0.8 * len(X_raw))
    train_idx, test_idx = indices[:train_size], indices[train_size:]
    
    X_train_raw, X_test_raw = X_raw[train_idx], X_raw[test_idx]
    y_train, y_test = y_final[train_idx], y_final[test_idx]
    
    # Scale Features
    X_train = scale_data(X_train_raw)
    x_min, x_max = X_train_raw.min(axis=0), X_train_raw.max(axis=0)
    x_range = x_max - x_min
    x_range[x_range == 0] = 1.0
    X_test = (X_test_raw - x_min) / x_range

    # Build Model
    layer_structure = [X_train.shape[1]] + HIDDEN_LAYERS + [num_outputs]
    model = Wrapper(layer_structure, LEARNING_RATE, mode=mode)

# remove this part when actually using i.e. after testing meaning : while deploying remove the print part and add something else
    print(f"Dataset: {FILE_PATH} | Mode: {mode.upper()}")
    print(f"Features: {X_train.shape[1]} | Output Neurons: {num_outputs}")
    print(f"Structure: {layer_structure}")
    print("-" * 30)

    for epoch in range(EPOCHS):
        shuffler = np.random.permutation(len(X_train))
        X_s, y_s = X_train[shuffler], y_train[shuffler]

        for i in range(0, len(X_train), BATCH_SIZE):
            model.training(X_s[i : i + BATCH_SIZE], y_s[i : i + BATCH_SIZE])
            
        if epoch % TERMINAL_PRINTER == 0:
            preds = model.testing(X_train)
            if mode == "classification":
                loss = -np.mean(np.sum(y_train * np.log(preds + 1e-9), axis=1))
                acc = np.mean(np.argmax(preds, axis=1) == np.argmax(y_train, axis=1))
                print(f"Epoch {epoch:4d} | Loss: {loss:.6f} | Acc: {acc:.4f}")
            else:
                loss = np.mean((preds - y_train)**2) # MSE
                print(f"Epoch {epoch:4d} | MSE Loss: {loss:.6f}")

    print("-" * 30)
    test_out = model.testing(X_test)
    if mode == "classification":
        test_acc = np.mean(np.argmax(test_out, axis=1) == np.argmax(y_test, axis=1))
        print(f"Final Test Accuracy: {test_acc:.4f}")
    else:
        test_mse = np.mean((test_out - y_test)**2)
        print(f"Final Test MSE: {test_mse:.6f}")