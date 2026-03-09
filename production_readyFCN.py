"""
the previous file of fully connected is not production ready i.e. thwew exists no way to properly clean the data 
so it dosent work for all data sets
"""


import pandas as pd
import numpy as np

# user interface to make it friction less
FILE_PATH        = "data.csv" # explains it self
TARGET_COLUMN    = -1 #both name or index works here
LEARNING_RATE    = 0.01 # the initial learning rate of the neural net
EPOCHS           = 100 # the number of epochs to be performed
BATCH_SIZE       = 32 # the size of batch in that said epoch 
HIDDEN_LAYERS    = [64, 128] #explains it self
TERMINAL_PRINTER = 10 # afetr how many epochs you want to print the accuracy 
DROPOUT_RATE     = 0.2  # what % of neurons are "masked"    
DECAY_ALPHA      = 0.9  # decay rate     
DECAY_STEPS      = 20   #every these steps the learning rate decays    
# actual program

#  DATA CLEANING
_DROP_HINTS = [
    "name", "id", "uuid", "email", "phone", "address",
    "url", "description", "comment", "notes", "title",
    "first", "last", "surname",
]
_BOOL_TRUE  = {"true", "yes", "y", "1", "t", "on"}
_BOOL_FALSE = {"false", "no", "n", "0", "f", "off"}


def _looks_like_freetext(series: pd.Series) -> bool:
    """
    Returns True if a string column looks like free-form text that
    can't be meaningfully label-encoded:
    - Almost every value is unique  (> 80 % unique)
    - AND the average string length is long  (> 15 chars)
    """
    if series.dtype != object:
        return False
    non_null = series.dropna()
    if len(non_null) == 0:
        return True
    pct_unique = non_null.nunique() / len(non_null)
    avg_len    = non_null.astype(str).str.len().mean()
    return pct_unique > 0.80 and avg_len > 15


def _is_boolean_col(series: pd.Series) -> bool:
    vals = set(series.dropna().astype(str).str.strip().str.lower().unique())
    return vals <= (_BOOL_TRUE | _BOOL_FALSE) and len(vals) >= 1


"""
Full cleaning pipeline (target column is left untouched):
1. Drop columns with > 60 % missing values.
2. Drop columns whose name hints they are identifiers / free-text.
3. Drop columns detected as free-text by content.
4. Boolean columns  →  0 / 1  int.
5. Numeric columns  →  fill NaN with column mean.
6. Low-cardinality string columns  →  integer label encoding.
7. Remaining high-cardinality strings  →  dropped (un-encodable).
"""
def clean_dataframe(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    dropped_log = []
    df = df.copy()

    feature_cols = [c for c in df.columns if c != target_col]

#Drop high-missing columns 
    missing_frac = df[feature_cols].isnull().mean()
    high_missing = missing_frac[missing_frac > 0.60].index.tolist()
    if high_missing:
        df.drop(columns=high_missing, inplace=True)
        dropped_log.append(f"  [>60% missing]      {high_missing}")
    feature_cols = [c for c in df.columns if c != target_col]

#Drop by name hints 
    hint_drops = [
        c for c in feature_cols
        if any(hint in c.lower() for hint in _DROP_HINTS)
    ]
    if hint_drops:
        df.drop(columns=hint_drops, inplace=True)
        dropped_log.append(f"  [name hints]        {hint_drops}")
    feature_cols = [c for c in df.columns if c != target_col]

#Drop free-text content columns
    freetext_drops = [c for c in feature_cols if _looks_like_freetext(df[c])]
    if freetext_drops:
        df.drop(columns=freetext_drops, inplace=True)
        dropped_log.append(f"  [free-text content] {freetext_drops}")
    feature_cols = [c for c in df.columns if c != target_col]

#Boolean
    for c in feature_cols:
        if _is_boolean_col(df[c]):
            df[c] = (
                df[c].astype(str).str.strip().str.lower()
                     .map(lambda v: 1 if v in _BOOL_TRUE else 0)
            )
#column mean 
    num_cols = df[feature_cols].select_dtypes(include=[np.number]).columns
    for c in num_cols:
        if df[c].isnull().any():
            df[c].fillna(df[c].mean(), inplace=True)
#Low-cardinality strings
    str_cols = df[feature_cols].select_dtypes(include=[object]).columns
    for c in str_cols:
        n_unique = df[c].nunique()
        if n_unique <= 50:          # reasonable cardinality threshold
            df[c].fillna("__missing__", inplace=True)
            cats = df[c].astype("category").cat
            df[c] = cats.codes
        else:
            # High-cardinality string we can't encode → drop
            df.drop(columns=[c], inplace=True)
            dropped_log.append(f"  [high-cardinality]  [{c}]")
    if dropped_log:
        print("Dropped columns:")
        for msg in dropped_log:
            print(msg)
    else:
        print("No columns dropped — all features encodable.")

    remaining = [c for c in df.columns if c != target_col]
    print(f"Remaining features : {len(remaining)}  {remaining}\n")
    return df


#  SCALING
def scale_data(X):
    x_min  = X.min(axis=0)
    x_max  = X.max(axis=0)
    x_range = x_max - x_min
    x_range[x_range == 0] = 1.0
    return (X - x_min) / x_range


#  MODEL
class FullyConnected:
    def __init__(self, input_size, out_size, lr):
        self.weights = np.random.randn(input_size, out_size) * np.sqrt(2.0 / input_size)
        self.bias    = np.zeros((1, out_size))
        self.lr      = lr

    def forward(self, input_data):
        self.last_input = input_data
        return np.dot(input_data, self.weights) + self.bias

    def backward(self, dL_dout):
        dW = np.dot(self.last_input.T, dL_dout)
        db = np.sum(dL_dout, axis=0, keepdims=True)
        dL_din = np.dot(dL_dout, self.weights.T)
        self.weights -= self.lr * dW
        self.bias    -= self.lr * db
        return dL_din


class Wrapper:
    def __init__(self, layer_sizes, lr, mode="classification", dropout_rate=0.0):
        self.layers       = []
        self.lr           = lr
        self.mode         = mode
        self.dropout_rate = dropout_rate
        for i in range(len(layer_sizes) - 1):
            self.layers.append(FullyConnected(layer_sizes[i], layer_sizes[i+1], lr))

    def update_lr(self, new_lr):
        """Push a new learning rate to the model and every layer."""
        self.lr = new_lr
        for layer in self.layers:
            layer.lr = new_lr

    def leaky_relu(self, z):
        return np.where(z > 0, z, 0.01 * z)

    def leaky_relu_derivative(self, z):
        return np.where(z > 0, 1, 0.01)

    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def training(self, X, labels):
        layer_inputs  = []   # pre-activation z at each layer
        dropout_masks = []   # inverted-dropout mask per hidden layer (None for output)

        out = X
        for i, layer in enumerate(self.layers):
            z = layer.forward(out)
            layer_inputs.append(z)

            if i < len(self.layers) - 1:          # hidden layer
                out = self.leaky_relu(z)
                if self.dropout_rate > 0.0:
# Inverted dropout: scale up during training so test needs no change
                    mask = (np.random.rand(*out.shape) > self.dropout_rate) \
                           / (1.0 - self.dropout_rate)
                    out  = out * mask
                    dropout_masks.append(mask)
                else:
                    dropout_masks.append(None)
            else:     
# output layer never dropout
                out = z if self.mode == "regression" else self.softmax(z)
                dropout_masks.append(None)

        error = (out - labels) / X.shape[0]

        for i in reversed(range(len(self.layers))):
            layer = self.layers[i]
            if i < len(self.layers) - 1:
                # Re-apply the same mask so masked neurons get zero gradient
                if dropout_masks[i] is not None:
                    error = error * dropout_masks[i]
                error = error * self.leaky_relu_derivative(layer_inputs[i])
            error = layer.backward(error)

    def testing(self, X):
# Inverted dropout means no adjustment needed at test time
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
        df = pd.read_csv(FILE_PATH)
    except FileNotFoundError:
        print(f"Error: '{FILE_PATH}' not found. Please provide a valid CSV.")
        exit()

    # Resolve target column name
    if isinstance(TARGET_COLUMN, int):
        target_name = df.columns[TARGET_COLUMN]
    else:
        target_name = TARGET_COLUMN

    if target_name not in df.columns:
        print(f"Error: target column '{target_name}' not found in dataset.")
        exit()


    print("=" * 45)
    print("  DATA CLEANING")
    print("=" * 45)
    df = clean_dataframe(df, target_col=target_name)
    df.dropna(subset=[target_name], inplace=True)

    y_raw = df[target_name].values
    X_raw = df.drop(columns=[target_name]).values.astype(float)

    unique_vals = np.unique(y_raw)
    if df[target_name].dtype == object or len(unique_vals) < max(2, len(y_raw) * 0.05):
        mode        = "classification"
        num_outputs = len(unique_vals)
        label_map   = {val: i for i, val in enumerate(unique_vals)}
        y_mapped    = np.array([label_map[v] for v in y_raw])
        y_final     = np.eye(num_outputs)[y_mapped]
    else:
        mode        = "regression"
        num_outputs = 1
        y_final     = y_raw.reshape(-1, 1).astype(float)

    indices    = np.random.permutation(len(X_raw))
    train_size = int(0.8 * len(X_raw))
    train_idx, test_idx = indices[:train_size], indices[train_size:]

    X_train_raw, X_test_raw = X_raw[train_idx], X_raw[test_idx]
    y_train,     y_test     = y_final[train_idx], y_final[test_idx]

    X_train  = scale_data(X_train_raw)
    x_min    = X_train_raw.min(axis=0)
    x_max    = X_train_raw.max(axis=0)
    x_range  = x_max - x_min
    x_range[x_range == 0] = 1.0
    X_test   = (X_test_raw - x_min) / x_range

    layer_structure = [X_train.shape[1]] + HIDDEN_LAYERS + [num_outputs]
    model = Wrapper(layer_structure, LEARNING_RATE, mode=mode, dropout_rate=DROPOUT_RATE)

    print("=" * 45)
    print("  TRAINING")
    print("=" * 45)
    print(f"Dataset   : {FILE_PATH}  |  Mode: {mode.upper()}")
    print(f"Features  : {X_train.shape[1]}  |  Output neurons: {num_outputs}")
    print(f"Structure : {layer_structure}")
    print(f"Dropout   : {DROPOUT_RATE}  |  LR decay: x{DECAY_ALPHA} every {DECAY_STEPS} epochs")
    print("-" * 45)

    current_lr = LEARNING_RATE

    for epoch in range(EPOCHS):

        # LR step decay
        if DECAY_STEPS > 0 and epoch > 0 and epoch % DECAY_STEPS == 0:
            current_lr *= DECAY_ALPHA
            model.update_lr(current_lr)
            print(f"  [LR decayed  →  {current_lr:.7f}]")

        shuffler     = np.random.permutation(len(X_train))
        X_s, y_s    = X_train[shuffler], y_train[shuffler]

        for i in range(0, len(X_train), BATCH_SIZE):
            model.training(X_s[i : i + BATCH_SIZE], y_s[i : i + BATCH_SIZE])

        if epoch % TERMINAL_PRINTER == 0:
            preds = model.testing(X_train)
            if mode == "classification":
                loss = -np.mean(np.sum(y_train * np.log(preds + 1e-9), axis=1))
                acc  = np.mean(np.argmax(preds, axis=1) == np.argmax(y_train, axis=1))
                print(f"Epoch {epoch:4d} | LR: {current_lr:.6f} | Loss: {loss:.6f} | Train Acc: {acc:.4f}")
            else:
                loss = np.mean((preds - y_train) ** 2)
                print(f"Epoch {epoch:4d} | LR: {current_lr:.6f} | MSE: {loss:.6f}")

    print("-" * 45)
    test_out = model.testing(X_test)
    if mode == "classification":
        test_acc = np.mean(np.argmax(test_out, axis=1) == np.argmax(y_test, axis=1))
        print(f"Final Test Accuracy : {test_acc:.4f}")
    else:
        test_mse = np.mean((test_out - y_test) ** 2)
        print(f"Final Test MSE      : {test_mse:.6f}")