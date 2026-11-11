import numpy as np
from abc import ABCMeta, abstractmethod

class Optimizer(metaclass=ABCMeta):
    """
    Classe base abstrata para os otimizadores da rede neuronal.
    Os otimizadores ajustam os parâmetros do modelo para minimizar a função de custo.
    """

    def __init__(self, learning_rate: float):
        """
        Inicializa o otimizador com uma taxa de aprendizagem.
        """
        self.learning_rate = learning_rate

    @abstractmethod
    def update(self, w: np.ndarray, grad_loss_w: np.ndarray) -> np.ndarray:
        """
        Atualiza os parâmetros (biases) com base no gradiente recebido.
        """
        raise NotImplementedError


class SGD(Optimizer):
    """
    Stochastic Gradient Descent (SGD) com Momentum.
    Acelera a convergência acumulando os gradientes passados.
    """

    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.0):
        """
        Inicializa o SGD com a taxa de aprendizagem e o fator de momentum.
        """
        super().__init__(learning_rate)
        self.momentum = momentum
        
        # Parâmetro estimado: gradiente acumulado das épocas anteriores
        self.retained_gradient = None

    def update(self, w: np.ndarray, grad_loss_w: np.ndarray) -> np.ndarray:
        """
        Atualiza e devolve os novos pesos usando o gradiente atual e o momentum.
        """
        if self.retained_gradient is None:
            # If not initialized, initialize it as a matrix of zeros with the exact same shape as the weights
            self.retained_gradient = np.zeros_like(w)

        self.retained_gradient = (self.momentum * self.retained_gradient) + ((1 - self.momentum) * grad_loss_w)

        # Compute and update the new weights (Wt)
        # Fórmula -> Wt = Wt-1 - (learning_rate * Vt)
        updated_weights = w - (self.learning_rate * self.retained_gradient)

        return updated_weights