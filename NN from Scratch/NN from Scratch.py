# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from google.colab import files
df = files.upload()

df = pd.read_csv('Concrete Compressive Strength.csv')

def mean_squared_error(y_true, y_pred):
    mse = np.mean((y_true - y_pred) * (y_true - y_pred))
    return mse

def r_squared(y_true, y_pred):
    # Residual sum of squares (RSS)
    rss = np.sum((y_true - y_pred) ** 2)
    # Total sum of squares (TSS)
    tss = np.sum((y_true - np.mean(y_true)) ** 2)
    # R-squared
    r2 = 1 - (rss / tss)
    return r2

# 1. Activation Functions:

def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    return z > 0

def mse_loss(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def mse_loss_derivative(y_true, y_pred):
    m = y_true.shape[0]
    return (y_pred - y_true) / m

# 2. Loss Function:

# sum_squared_error_loss():
def sum_squared_error_loss(y_train, y_predict):
  loss = round(((y_predict - y_train) * (y_predict - y_train)).sum(), 2)

  return loss

# sum_squared_error_derivative():
def sum_squared_error_derivative(y_train, y_predict):
  loss_derivative = 2 * (y_predict - y_train)

  return loss_derivative

# 3. Forward Propagation:

def forward_propagation(x1_in, all_weights, all_biases, layer_sizes):

    all_h = [x1_in]  # all_h will store the activations
    all_f = []  # all_f will store the pre-activations

    act = x1_in

    for i in range(1, len(layer_sizes) - 1):
        pre = np.matmul(all_weights[i-1], act) + all_biases[i-1]
        act = relu(pre)

        all_f.append(pre)
        all_h.append(act)


    n1_out = np.matmul(all_weights[len(layer_sizes) - 2], act) + all_biases[len(layer_sizes) - 2]
    act_final = n1_out
    all_f.append(n1_out)  # Store pre-activation of output layer
    all_h.append(act_final)  # Store activation of output layer

    return n1_out, all_h, all_f

# 4. Backward Propagation:

def backward_propagation(y_true, all_weights, all_biases, all_h, all_f, layer_sizes, clip_value=5.0):

    L = len(layer_sizes) - 1

    all_dl_dweights = []
    all_dl_dbiases = []

    d_pre = mse_loss_derivative(y_true.T, all_h[L])
    dl_dweights = np.dot(d_pre, all_h[L-1].T)
    dl_dbiases = np.sum(d_pre, axis=1, keepdims=True)

    dl_dweights = np.clip(dl_dweights, -clip_value, clip_value)
    dl_dbiases = np.clip(dl_dbiases, -clip_value, clip_value)


    all_dl_dweights.append(dl_dweights)
    all_dl_dbiases.append(dl_dbiases)


    for i in range(L-1, 0, -1):
        d_act = np.matmul(all_weights[i].T, d_pre)
        d_pre = d_act * relu_derivative(all_f[i-1])

        dl_dweights = np.matmul(d_pre, all_h[i-1].T)

        dl_dweights = np.clip(dl_dweights, -clip_value, clip_value)
        dl_dbiases = np.clip(dl_dbiases, -clip_value, clip_value)


        all_dl_dweights.append(dl_dweights)
        all_dl_dbiases.append(dl_dbiases)

    return all_dl_dweights, all_dl_dbiases

# Parameter Initialization
def init_params(layer_sizes):
    all_weights = []
    all_biases = []

    for i in range(1, len(layer_sizes)):
        if i == len(layer_sizes) - 1:
            weights = np.random.randn(layer_sizes[i], layer_sizes[i-1])
        else:
            weights = np.random.randn(layer_sizes[i], layer_sizes[i-1])

        biases = np.zeros((layer_sizes[i], 1))

        all_weights.append(weights)
        all_biases.append(biases)

    return all_weights, all_biases

def update_parameters(all_weights, all_biases, all_dl_dweights, all_dl_dbiases, learning_rate):
    # Update each layer's weights and biases
    for i in range(len(all_weights)):
        f = abs((len(all_weights)-1) - i)
        all_weights[i] -= learning_rate * all_dl_dweights[f]
        all_biases[i] -= learning_rate * all_dl_dbiases[f]
    return all_weights, all_biases

def mean_squared_error(y_true, y_pred):
    mse = np.mean((y_true - y_pred) * (y_true - y_pred))
    return mse

def r_squared(y_true, y_pred):
    # Residual sum of squares (RSS)
    rss = np.sum((y_true - y_pred) ** 2)
    # Total sum of squares (TSS)
    tss = np.sum((y_true - np.mean(y_true)) ** 2)
    # R-squared
    r2 = 1 - (rss / tss)
    return r2

def train(X, y, layer_sizes, learning_rate=0.0001, epochs=1000):
    all_weights, all_biases = init_params(layer_sizes)
    for epoch in range(epochs):

        y_pred, all_h, all_f = forward_propagation(X, all_weights, all_biases, layer_sizes)

        loss = mse_loss(y.T, y_pred)

        all_dl_dweights, all_dl_dbiases = backward_propagation(y, all_weights, all_biases, all_h, all_f, layer_sizes)

        all_weights, all_biases = update_parameters(all_weights, all_biases, all_dl_dweights, all_dl_dbiases, learning_rate)

        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {loss}")

    return all_weights, all_biases, y_pred

x1_in = df.iloc[:,:-1].values
y = df.iloc[:,-1].values
y = y.reshape(-1,1)

x1_in, x_test, y, y_test = train_test_split(x1_in, y, test_size=0.4, random_state=42)

x_test = x_test.transpose()
x1_in = x1_in.transpose()
num_features = x1_in.shape[0]

n_hid_layer = int(input('How many layers do you want in this neural network: '))
n_unites = []
n_unites.append(num_features)
for n_hid in range(n_hid_layer):
    unites = int(input(f'Insert the number of hidden unites in layer {n_hid + 1} : '))
    n_unites.append(unites)

n_unites.append(1)

all_weghit, all_biases, y_pred = train(x1_in, y, n_unites, learning_rate=0.01, epochs=100)

RFC = r_squared(y_test, y_pred)
print(f"R-squared: {RFC}")

# Compute mean squared error
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")

"""'''For hyperparameters; if the derevative for the parameters negative , then it should to increase the parameters, and if the derevative was positive, then the parameters should decrease, also the learning rate is important, it make how the change is huge.
Also the number of layers and the number of hidden unites in each layer make the model overfitting or underfitting.
For ReLU function; the advantege is being simple because it's efficient ,  it involves simple thresholding and does not require exponentiation or complex operations, and the disadvantages "One of the key issues with ReLU is the "dying ReLU" problem, where neurons can get stuck during training and always output zero", also "Not Centered Around Zero" : ReLU outputs values that are always non-negative (i.e., zero or positive).
'''
"""