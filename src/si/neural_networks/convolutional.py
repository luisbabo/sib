import copy
from typing import Tuple, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from si.neural_networks.layers import Layer
from si.neural_networks.optimizers import Optimizer


# ----------------------------------------------------------------------------------------------
# helper functions (already implemented)
# ----------------------------------------------------------------------------------------------

def compute_padding(input_size: int, kernel_size: int, stride: int, padding: Union[str, int]) -> Tuple[int, int]:
    """
    Compute how many zeros to add before and after one spatial dimension.

    Parameters
    ----------
    input_size: int
        The height or the width of the input.
    kernel_size: int
        The size of the kernel (or pooling window).
    stride: int
        The step between two windows.
    padding: str or int
        'valid' (no padding), 'same' (output size = ceil(input_size / stride)) or an integer.

    Returns
    -------
    Tuple[int, int]
        The number of zeros before and after.
    """
    if padding == 'valid':
        return 0, 0
    if padding == 'same':
        output_size = int(np.ceil(input_size / stride))
        total = max((output_size - 1) * stride + kernel_size - input_size, 0)
        return total // 2, total - total // 2
    if isinstance(padding, int) and padding >= 0:
        return padding, padding
    raise ValueError("padding must be 'valid', 'same' or a non-negative integer")


def output_size(input_size: int, kernel_size: int, stride: int, pad: Tuple[int, int]) -> int:
    """Number of window positions along one dimension: (n + p_before + p_after - k) // s + 1."""
    return (input_size + pad[0] + pad[1] - kernel_size) // stride + 1


def extract_patches(X: np.ndarray, kernel_size: int, stride: int) -> np.ndarray:
    """
    Extract all the (kernel_size x kernel_size) windows of a batch of images.

    Parameters
    ----------
    X: numpy.ndarray
        Input of shape (n_examples, height, width, channels), already padded.

    Returns
    -------
    numpy.ndarray
        Patches of shape (n_examples, out_height, out_width, kernel_size, kernel_size, channels).
        This is a view: no data is copied.
    """
    # sliding_window_view puts the window dimensions at the end: (n, H', W', C, k, k)
    windows = sliding_window_view(X, (kernel_size, kernel_size), axis=(1, 2))
    windows = windows[:, ::stride, ::stride]
    return windows.transpose(0, 1, 2, 4, 5, 3)


# ----------------------------------------------------------------------------------------------
# layers
# ----------------------------------------------------------------------------------------------

class Conv2D(Layer):
    """
    2D convolutional layer. Inputs and outputs are 4D tensors (n_examples, height, width, channels).
    """

    def __init__(self, n_filters: int, kernel_size: int = 3, stride: int = 1,
                 padding: Union[str, int] = 'valid', input_shape: tuple = None):
        """
        Initialize the convolutional layer.

        Parameters
        ----------
        n_filters: int
            The number of filters (kernels) = depth of the output.
        kernel_size: int
            The height and width of each kernel.
        stride: int
            The step between two consecutive windows.
        padding: str or int
            'valid', 'same' or the number of zeros to add on each side.
        input_shape: tuple
            The shape of one example (height, width, channels). Only needed for the first layer.
        """
        super().__init__()
        self.n_filters = n_filters
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self._input_shape = input_shape

        # estimated parameters
        self.weights = None   # (kernel_size, kernel_size, in_channels, n_filters)
        self.biases = None    # (1, n_filters)
        self.w_opt = None
        self.b_opt = None

        # cached for the backward propagation
        self.input = None
        self.patches = None

    def _paddings(self):
        """Return the padding of the height and of the width: ((before, after), (before, after))."""
        h, w, _ = self.input_shape()
        pad_h = compute_padding(h, self.kernel_size, self.stride, self.padding)
        pad_w = compute_padding(w, self.kernel_size, self.stride, self.padding)
        return pad_h, pad_w

    def initialize(self, optimizer: Optimizer) -> 'Conv2D':
        """
        Initialize the kernels and the biases.
        """
        # 1. in_channels is the last dimension of the input shape
        in_channels = self._input_shape[-1]
        
        # 2. weights: np.random.randn(...) * sqrt(2 / (k * k * in_channels)) (He initialization)
        # The shape is (kernel_size, kernel_size, in_channels, n_filters)
        k = self.kernel_size
        std = np.sqrt(2.0 / (k * k * in_channels))
        self.weights = np.random.randn(k, k, in_channels, self.n_filters) * std
        
        # 3. biases: zeros with shape (1, n_filters)
        self.biases = np.zeros((1, self.n_filters))
        
        # 4. w_opt and b_opt: one deep copy of the optimizer each
        self.w_opt = copy.deepcopy(optimizer)
        self.b_opt = copy.deepcopy(optimizer)
        
        return self

    def parameters(self) -> int:
        """Number of learnable parameters (weights + biases)."""
        # np.prod calculates the product of all elements in the shape tuple
        weights_params = np.prod(self.weights.shape)
        biases_params = np.prod(self.biases.shape)
        return int(weights_params + biases_params)

    def output_shape(self) -> tuple:
        """
        Shape of the output of one example: (out_height, out_width, n_filters).
        """
        h, w, _ = self.input_shape()
        pad_h, pad_w = self._paddings()
        
        out_height = output_size(h, self.kernel_size, self.stride, pad_h)
        out_width = output_size(w, self.kernel_size, self.stride, pad_w)
        
        return (out_height, out_width, self.n_filters)

    def forward_propagation(self, input: np.ndarray, training: bool) -> np.ndarray:
        """
        Convolve the kernels over the input.
        """
        self.input = input
        
        n_examples = input.shape[0]
        in_channels = input.shape[3]
        
        pad_h, pad_w = self._paddings()
        padding_config = ((0, 0), pad_h, pad_w, (0, 0))
        padded_input = np.pad(input, pad_width=padding_config, mode='constant', constant_values=0)
        
        self.patches = extract_patches(padded_input, self.kernel_size, self.stride)
        
        _, oh, ow, k, _, c = self.patches.shape
        
        windows_2d = self.patches.reshape(n_examples * oh * ow, k * k * c)
        weights_2d = self.weights.reshape(k * k * c, self.n_filters)
        
        # Perform the matrix multiplication and add biases
        output_2d = np.dot(windows_2d, weights_2d) + self.biases
        
        output = output_2d.reshape(n_examples, oh, ow, self.n_filters)
        
        return output

    def backward_propagation(self, output_error: np.ndarray) -> np.ndarray:
        """
        Compute the gradients, update the kernels and biases, and return the error of the input.

        Algorithm
        ---------
        1. reshape output_error to E with shape (n * oh * ow, n_filters);
        2. weights_error = windows.T @ E, reshaped to the shape of the weights;
        3. bias_error = sum of E over the rows (keepdims=True);
        4. windows_error = E @ kernels.T, reshaped to (n, oh, ow, k, k, c);
        5. col2im: create a zero array with the padded input shape and, for every (i, j) in the kernel,
           add windows_error[:, :, :, i, j, :] to input_error[:, i:i + s*oh:s, j:j + s*ow:s, :];
        6. remove the padding;
        7. update the weights and the biases with w_opt and b_opt;
        8. return the input error.

        Parameters
        ----------
        output_error: numpy.ndarray
            dE/dY, shape (n_examples, out_height, out_width, n_filters).

        Returns
        -------
        numpy.ndarray
            dE/dX, shape (n_examples, height, width, channels).
        """
        n, oh, ow, n_filters = output_error.shape
        _, _, _, k, _, c = self.patches.shape
        
        E = output_error.reshape(n * oh * ow, n_filters)
        windows_2d = self.patches.reshape(n * oh * ow, k * k * c)
        
        weights_error_2d = np.dot(windows_2d.T, E)
        weights_error = weights_error_2d.reshape(self.weights.shape)
        
        bias_error = np.sum(E, axis=0, keepdims=True)
        
        weights_2d = self.weights.reshape(k * k * c, n_filters)
        windows_error_2d = np.dot(E, weights_2d.T)
        windows_error = windows_error_2d.reshape(n, oh, ow, k, k, c)
        
        s = self.stride
        pad_h, pad_w = self._paddings()
        
        orig_h, orig_w = self.input.shape[1], self.input.shape[2]
        padded_shape = (n, orig_h + pad_h[0] + pad_h[1], orig_w + pad_w[0] + pad_w[1], c)
        
        input_error_padded = np.zeros(padded_shape)
        
        for i in range(k):
            for j in range(k):
                input_error_padded[:, i:i+s*oh:s, j:j+s*ow:s, :] += windows_error[:, :, :, i, j, :]
                
        input_error = input_error_padded[
            :,
            pad_h[0] : padded_shape[1] - pad_h[1],
            pad_w[0] : padded_shape[2] - pad_w[1],
            :
        ]
        
        if self.w_opt is not None and self.b_opt is not None:
            self.weights = self.w_opt.update(self.weights, weights_error)
            self.biases = self.b_opt.update(self.biases, bias_error)
            
        return input_error

class Flatten(Layer):
    """
    Reshape (n_examples, height, width, channels) into (n_examples, height * width * channels),
    so that a DenseLayer can follow the convolutional part.
    """

    def __init__(self, input_shape: tuple = None):
        super().__init__()
        self._input_shape = input_shape

    def parameters(self) -> int:
        return 0

    def output_shape(self) -> tuple:
        return (int(np.prod(self.input_shape())),)

    def forward_propagation(self, input: np.ndarray, training: bool) -> np.ndarray:
        return input.reshape(input.shape[0], -1)

    def backward_propagation(self, output_error: np.ndarray, training: bool = False) -> np.ndarray:
        return output_error.reshape(output_error.shape[0], *self.input_shape())

# Exercise 19: implement the MaxPooling2D class here.

class MaxPooling2D(Layer):
    """
    Max Pooling 2D layer. Extracts the maximum value from spatial windows.
    """

    def __init__(self, pool_size: int = 2, stride: int = None, input_shape: tuple = None):
        super().__init__()
        self.pool_size = pool_size
        # If stride is not provided, it defaults to pool_size
        self.stride = stride if stride is not None else pool_size
        self._input_shape = input_shape

        # Cached for backward propagation
        self.input = None
        self.argmax = None

    def parameters(self) -> int:
        """MaxPooling layers have no learnable parameters."""
        return 0

    def output_shape(self) -> tuple:
        """
        Calculates the output shape: ((h - p) // s + 1, (w - p) // s + 1, c).
        """
        h, w, c = self.input_shape()
        out_h = (h - self.pool_size) // self.stride + 1
        out_w = (w - self.pool_size) // self.stride + 1
        return (out_h, out_w, c)

    def forward_propagation(self, input: np.ndarray, training: bool = False) -> np.ndarray:
        """
        Extract windows, keep the max per window and channel, and store its position.
        """
        self.input = input
        
        patches = extract_patches(input, self.pool_size, self.stride)
        
        n, oh, ow, p1, p2, c = patches.shape
        
        patches_reshaped = patches.reshape(n, oh, ow, p1 * p2, c)
        output = np.max(patches_reshaped, axis=3)
        self.argmax = np.argmax(patches_reshaped, axis=3)
        
        return output

    def backward_propagation(self, output_error: np.ndarray) -> np.ndarray:
        """
        The error flows only to the pixel that was the maximum in the forward pass.
        """
        n, oh, ow, c = output_error.shape
        p = self.pool_size
        
        windows_error_reshaped = np.zeros((n, oh, ow, p * p, c))
        
        np.put_along_axis(
            windows_error_reshaped, 
            np.expand_dims(self.argmax, axis=3), 
            np.expand_dims(output_error, axis=3), 
            axis=3
        )
        
        windows_error = windows_error_reshaped.reshape(n, oh, ow, p, p, c)
        
        input_error = np.zeros_like(self.input)
        s = self.stride
        
        for i in range(p):
            for j in range(p):
                input_error[:, i:i+s*oh:s, j:j+s*ow:s, :] += windows_error[:, :, :, i, j, :]
                
        return input_error
