import numpy as np
from si.neural_networks.layers import Layer

class Dropout(Layer):
    """
    Camada de Dropout para regularização.
    Ignora aleatoriamente um conjunto de neurónios durante o treino para evitar overfitting.
    """
    def __init__(self, probability: float):
        """
        Inicializa a camada com a probabilidade de dropout.
        """
        super().__init__()
        
        # Garantir que a probabilidade é válida (entre 0 e 1, excluindo o 1 para evitar divisão por zero)
        if not (0 <= probability < 1):
            raise ValueError("A probabilidade de dropout deve ser um valor entre 0 (inclusive) e 1 (exclusivo).")
            
        self.probability = probability
        
        self.mask = None
        self.input = None
        self.output = None
        self._input_shape = None

    def forward_propagation(self, input: np.ndarray, training: bool = False) -> np.ndarray:
        """
        Realiza a propagação para a frente. Aplica a máscara no treino, 
        e não faz nada na inferência.
        """
        self.input = input
        self._input_shape = input.shape
        
        if training:
            scaling_factor = 1 / (1 - self.probability)
            
            self.mask = np.random.binomial(1, 1 - self.probability, size=input.shape)
            
            self.output = input * self.mask * scaling_factor
            
            return self.output
        else:
            self.output = input
            return self.output

    def backward_propagation(self, output_error: np.ndarray) -> np.ndarray:
        """
        Realiza a retropropagação multiplicando o erro pela máscara calculada no forward.
        """
        return output_error * self.mask

    def output_shape(self) -> tuple:
        """
        Devolve o formato de saída, que é igual ao de entrada.
        """
        return self._input_shape

    def parameters(self) -> int:
        """
        Devolve o número de parâmetros treináveis (sempre 0).
        """
        return 0


if __name__ == '__main__':
    # 12.2
    np.random.seed(42)
    
    dropout = Dropout(probability=0.5)
    
    test_input = np.ones((4, 4))
    
    print("--- INPUT ORIGINAL ---")
    print(test_input)
    
    print("\n--- OUTPUT MODO TREINO (training=True) ---")
    out_train = dropout.forward_propagation(test_input, training=True)
    print(out_train)
    
    print("\n--- OUTPUT MODO INFERÊNCIA (training=False) ---")
    out_infer = dropout.forward_propagation(test_input, training=False)
    print(out_infer)