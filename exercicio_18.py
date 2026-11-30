import numpy as np
from si.data.dataset import Dataset
from si.model_selection.split import train_test_split
from si.model_selection.randomized_search import randomized_search_cv, log_uniform
from si.metrics.accuracy import accuracy
from si.neural_networks.neural_network import NeuralNetwork
from si.neural_networks.dense_layer import DenseLayer
from si.neural_networks.activation_layer import SigmoidActivation

X_dummy = np.random.rand(200, 32)
y_dummy = np.random.randint(0, 2, size=200)
dataset = Dataset(X=X_dummy, y=y_dummy)

train_dataset, test_dataset = train_test_split(dataset, test_size=0.2, random_state=42)

# 3. Criar a função build_network com os hiperparâmetros exigidos
def build_network(learning_rate: float, batch_size: int, epochs: int) -> NeuralNetwork:
    """
    Constrói a arquitetura do Exercício 16 injetando os hiperparâmetros a otimizar.
    """
    # A passagem da learning_rate pode ser no otimizador ou na rede, dependendo da tua implementação
    # Ajusta a chamada conforme a assinatura da tua classe NeuralNetwork
    net = NeuralNetwork(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate)
    
    # Arquitetura (32 features de entrada -> classificação binária)
    # Nota: Ajusta o número de nós da DenseLayer intermédia se no Ex16 tiveres usado outro valor
    net.add(DenseLayer(32, input_shape=(32,))) 
    net.add(SigmoidActivation())
    net.add(DenseLayer(1, input_shape=(32,))) 
    net.add(SigmoidActivation())
    return net

# 4. Configurar e correr o randomized_search_cv
print("A iniciar a pesquisa aleatória (Randomized Search)...")
grid = {
    'learning_rate': log_uniform(1e-4, 1e-1),
    'batch_size': [8, 16, 32, 64],
    'epochs': [50, 100, 200]
}

resultados = randomized_search_cv(
    model=build_network,
    dataset=train_dataset, # Pesquisa apenas no conjunto de treino
    hyperparameter_grid=grid,
    scoring=accuracy,
    cv=3,
    n_iter=20,
    seed=42 # Para resultados consistentes
)

best_config = resultados['best_hyperparameters']
print(f"\nMelhor configuração encontrada: {best_config}")
print(f"Melhor accuracy na validação cruzada: {resultados['best_score']:.4f}")

# 5. Voltar a treinar a melhor configuração em todo o training set e avaliar no test set
print("\nA treinar o melhor modelo em todo o Training Set...")
best_model = build_network(**best_config)
best_model.fit(train_dataset)

best_preds = best_model.predict(test_dataset)
best_test_acc = accuracy(test_dataset.y, best_preds)
print(f"Accuracy da melhor configuração no Test Set: {best_test_acc:.4f}")

# 6. Comparar com os hiperparâmetros fixos do Exercício 16
print("\nA treinar o modelo Baseline do Exercício 16 para comparação...")
baseline_model = build_network(learning_rate=0.01, batch_size=16, epochs=100)
baseline_model.fit(train_dataset)

baseline_preds = baseline_model.predict(test_dataset)
baseline_test_acc = accuracy(test_dataset.y, baseline_preds)

print(f"Accuracy do modelo Baseline no Test Set: {baseline_test_acc:.4f}")

# Conclusão
if best_test_acc > baseline_test_acc:
    print("\nConclusão: O tuning ajudou! O modelo otimizado superou o baseline.")
elif best_test_acc == baseline_test_acc:
    print("\nConclusão: O tuning obteve um resultado igual ao baseline.")
else:
    print("\nConclusão: O tuning não melhorou a performance face ao baseline no test set.")