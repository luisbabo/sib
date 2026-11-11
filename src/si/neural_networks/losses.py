import numpy as np
from abc import ABCMeta, abstractmethod

class LossFunction(metaclass=ABCMeta):
    """
    Classe base abstrata para as funções de custo (loss functions) da rede neuronal.
    Quantifica a diferença entre os valores previstos e os valores reais.
    """

    @abstractmethod
    def loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calcula o custo (loss) com base nos valores reais (y_true) e nos valores previstos (y_pred).
        """
        raise NotImplementedError

    @abstractmethod
    def derivative(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """
        Calcula a derivada da função de custo com base nos valores reais (y_true) e nos valores previstos (y_pred).
        """
        raise NotImplementedError


class MeanSquaredError(LossFunction):
    """
    Função de custo Mean Squared Error (MSE).
    Mede a média das diferenças ao quadrado entre os valores previstos e os reais.
    Ideal para tarefas de regressão.
    """
    
    def loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calcula o Erro Quadrático Médio: 1/n * sum((y - y*)^2).
        """
        return np.mean(np.square(y_true - y_pred))

    def derivative(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """
        Calcula a derivada do MSE em ordem às previsões: (2/n) * (Y* - Y).
        """
        n = y_true.size
        
        return (2 / n) * (y_pred - y_true)

class BinaryCrossEntropy(LossFunction):
    """
    Função de custo Binary Cross-Entropy.
    Quantifica a diferença entre as probabilidades previstas e as classes binárias reais.
    """
    
    def loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calcula o custo Binary Cross-Entropy de acordo com a fórmula:
        L = - sum(y * log(y*) + (1 - y) * log(1 - y*))
        """
        p = np.clip(y_pred, 1e-15, 1 - 1e-15)
        
        return -np.sum(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))

    def derivative(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """
        Calcula a derivada da Binary Cross-Entropy em ordem às previsões (Y*):
        dL/dY* = (-Y / Y*) + ((1 - Y) / (1 - Y*))
        """
        p = np.clip(y_pred, 1e-15, 1 - 1e-15)
        
        return -(y_true / p) + ((1 - y_true) / (1 - p))


class CategoricalCrossEntropy(LossFunction):
    """
    Função de custo Categorical Cross-Entropy.
    Aplicada a problemas de classificação multiclasse (ex: 3 ou mais categorias).
    Mede a diferença entre as probabilidades previstas (y_pred) e as classes reais em one-hot encoding (y_true).
    """

    def loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calcula o custo Categorical Cross-Entropy.
        Fórmula: L = - sum(y * log(y*))
        """
        # Nota do guião: usar np.clip para evitar log(0)
        p = np.clip(y_pred, 1e-15, 1 - 1e-15)
        
        # Tradução exata do somatório do diapositivo
        return -np.sum(y_true * np.log(p))

    def derivative(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """
        Calcula a derivada da função de custo em ordem às previsões.
        Fórmula: dL/dY = - (Y / Y*)
        """
        # Nota do guião: usar np.clip para evitar divisão por 0
        p = np.clip(y_pred, 1e-15, 1 - 1e-15)
        
        # Tradução da fração algébrica do diapositivo
        return -(y_true / p)