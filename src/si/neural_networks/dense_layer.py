import numpy as np
from si.neural_networks.layers import Layer

class DenseLayer(Layer):
        
    def __init__(self, n_units: int, input_shape: tuple = None):
        super().__init__()
        self.n_units = n_units
        self._input_shape = input_shape
        self.input = None
        self.output = None
        self.weights = None
        self.biases = None
        self.optimizer = None

    def initialize(self, optimizer=None):
        n_features = self._input_shape[0]
        self.weights = np.random.uniform(-0.5, 0.5, (n_features, self.n_units))
        self.biases = np.zeros((1, self.n_units))
        self.optimizer = optimizer
        return self

    def parameters(self):
        return np.prod(self.weights.shape) + np.prod(self.biases.shape)

    def forward_propagation(self, input: np.ndarray, training: bool = False) -> np.ndarray:
        self.input = input
        self.output = np.dot(self.input, self.weights) + self.biases
        return self.output
    
    def backward_propagation(self, output_error: np.ndarray) -> np.ndarray:
        # input_error = dE/dX
        input_error = np.dot(output_error, self.weights.T)
        
        # weights_error = dE/dW
        weights_error = np.dot(self.input.T, output_error)
        
        # bias_error = dE/dB
        bias_error = np.sum(output_error, axis=0, keepdims=True)
        
        # atualiza weights e biases com o optimizer
        if self.optimizer is not None:
            self.weights = self.optimizer.update(self.weights, weights_error)
            self.biases = self.optimizer.update(self.biases, bias_error)
            
        # devolve input_error
        return input_error

    def output_shape(self) -> tuple:
        return (self.n_units,)


if __name__ == '__main__':
    class NoUpdate:
        def update(self, w, grad):
            return w

    mse = lambda Y, P: np.mean((Y - P) ** 2)
    mse_derivative = lambda Y, P: 2 * (P - Y) / Y.size

    np.random.seed(0)
    X, Y = np.random.rand(4, 3), np.random.rand(4, 2)
    
    layer = DenseLayer(2, (3,)).initialize(NoUpdate())
    out = layer.forward_propagation(X, training=True)
    
    analytic = X.T @ mse_derivative(Y, out)

    numeric, eps = np.zeros_like(layer.weights), 1e-6
    for i in range(3):
        for j in range(2):
            layer.weights[i, j] += eps
            lp = mse(Y, layer.forward_propagation(X, True))
            
            layer.weights[i, j] -= 2 * eps
            lm = mse(Y, layer.forward_propagation(X, True))
            
            layer.weights[i, j] += eps
            numeric[i, j] = (lp - lm) / (2 * eps)

    diferenca = np.abs(numeric - analytic).max()
    print("--- Teste de Retropropagação (Gradient Checking) ---")
    print(f"Diferença máxima entre analítico e numérico: {diferenca}")