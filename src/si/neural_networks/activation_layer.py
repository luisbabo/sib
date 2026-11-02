import numpy as np
from abc import ABCMeta, abstractmethod
from si.neural_networks.layers import Layer

class ActivationLayer(Layer, metaclass=ABCMeta):
    """
    Classe base abstrata para todas as camadas de ativação.
    As camadas de ativação introduzem não-linearidade à rede e não possuem parâmetros treináveis.
    """

    def __init__(self):
        super().__init__()
        self.input = None
        self.output = None
        self._input_shape = None

    @abstractmethod
    def activation_function(self, input: np.ndarray) -> np.ndarray:
        """
        Aplica a função de ativação matemática ao input.
        Deve ser implementada pelas classes filhas.
        """
        raise NotImplementedError

    @abstractmethod
    def derivative(self, input: np.ndarray) -> np.ndarray:
        """
        Calcula a derivada da função de ativação para um dado input.
        Deve ser implementada pelas classes filhas.
        """
        raise NotImplementedError

    def forward_propagation(self, input: np.ndarray, training: bool = False) -> np.ndarray:
        """
        Realiza a propagação para a frente aplicando a função de ativação.
        """
        self.input = input
        
        self.output = self.activation_function(self.input)
        
        return self.output

    def backward_propagation(self, output_error: np.ndarray) -> np.ndarray:
        """
        Realiza a retropropagação do erro através da função de ativação.
        """
        input_error = self.derivative(self.input) * output_error
        
        return input_error

    def output_shape(self) -> tuple:
        """
        Devolve a forma do output, que nas camadas de ativação é sempre igual à do input.
        """
        return self._input_shape

    def parameters(self) -> int:
        """
        Devolve o número de parâmetros treináveis (sempre 0 para ativações).
        """
        return 0


class ReLUActivation(ActivationLayer):
    """
    Camada de ativação ReLU .
    Devolve o próprio valor se for positivo e zero caso contrário.
    """
    
    def activation_function(self, input: np.ndarray) -> np.ndarray:
        """
        Aplica a função ReLU: f(x) = max(0, x)
        """
        return np.maximum(0, input)

    def derivative(self, input: np.ndarray) -> np.ndarray:
        """
        Aplica a derivada da ReLU: 
        f'(x) = 1 se x >= 0, caso contrário 0
        """
        return (input >= 0).astype(int)


class SigmoidActivation(ActivationLayer):
    """
    Camada de ativação Sigmóide.
    Comprime os valores de entrada para um intervalo entre 0 e 1.
    Ideal para camadas de saída em classificação binária.
    """
    
    def activation_function(self, input: np.ndarray) -> np.ndarray:
        """
        Aplica a função sigmóide: f(x) = 1 / (1 + e^(-x))
        """
        return 1 / (1 + np.exp(-input))

    def derivative(self, input: np.ndarray) -> np.ndarray:
        """
        Aplica a derivada da sigmóide: f'(x) = f(x) * (1 - f(x))
        """
        sig_x = self.activation_function(input)
        return sig_x * (1 - sig_x)


class TanhActivation(ActivationLayer):
    """
    Camada de ativação Tangente Hiperbólica (Tanh).
    Comprime os valores para um intervalo entre -1 e 1.
    """
    
    def activation_function(self, input: np.ndarray) -> np.ndarray:
        """
        Aplica a função Tanh.
        O NumPy já implementa de forma otimizada a fórmula (e^x - e^-x) / (e^x + e^-x).
        """
        return np.tanh(input)

    def derivative(self, input: np.ndarray) -> np.ndarray:
        """
        Aplica a derivada da Tanh: f'(x) = 1 - f(x)^2
        """
        tanh_x = self.activation_function(input)
        return 1 - np.square(tanh_x)

# exercicio 13
class SoftmaxActivation(ActivationLayer):
    """
    Camada de ativação Softmax.
    Transforma os outputs numa distribuição de probabilidade (a soma dá 1).
    Usada em problemas de classificação multiclasse.
    """
    
    def activation_function(self, input: np.ndarray) -> np.ndarray:
        """
        Aplica a função Softmax com estabilidade numérica.
        """
        
        exp = np.exp(input -np.max(input, axis=1, keepdims=True))  # Subtrai o máximo para estabilidade
        return exp / np.sum(exp, axis=1, keepdims=True)  
    
    def derivative(self, input: np.ndarray) -> np.ndarray:
        """
        Aplica a derivada simplificada da Softmax pedida no guião: 
        f'(x) = f(x) * (1 - f(x))
        """
        softmax_x = self.activation_function(input)
        return softmax_x * (1 - softmax_x)