import itertools
import numpy as np
from typing import Callable, Dict, Any
from si.data.dataset import Dataset
from si.model_selection.split import k_fold_indices
from si.model_selection.cross_validation import build_model

def grid_search_cv(model, 
                   dataset: Dataset, 
                   hyperparameter_grid: Dict[str, list], 
                   scoring: Callable = None, 
                   cv: int = 5, 
                   seed: int = None) -> Dict[str, Any]:
    """
    Executa a pesquisa em grelha (Grid Search) com validação cruzada K-Fold
    para encontrar a melhor configuração de hiperparâmetros para um modelo.
    """
    
    # 1. Create the k folds once (the same folds for every configuration)
    folds = k_fold_indices(dataset, cv=cv, seed=seed)
    
    # 2. Compute all combinations of the hyperparameter values
    keys = list(hyperparameter_grid.keys())
    values = list(hyperparameter_grid.values())
    combinations = [dict(zip(keys, combo)) for combo in itertools.product(*values)]
    
    # Inicializa o dicionário de retorno (Step 5 requirements)
    results = {'hyperparameters': [],'scores': []}
    
    # For each combination:
    for config in combinations:
        scores = []
        
        # ia - for each fold, build a fresh model with these hyperparameters
        for train_idx, test_idx in folds:
            fresh_model = build_model(model, config)
            
            # Divide os dados - usa os índices gerados
            train_dataset = Dataset(dataset.X[train_idx], dataset.y[train_idx])
            test_dataset = Dataset(dataset.X[test_idx], dataset.y[test_idx])
            
            # ib - fit it on the training folds and score it on the validation fold
            fresh_model.fit(train_dataset)
            
            # Utiliza scoring customizado, se providenciado
            if scoring is not None:
                preds = fresh_model.predict(test_dataset)
                score = scoring(test_dataset.y, preds)
            else:
                score = fresh_model.score(test_dataset)
                
            scores.append(score)
            
        # ic. save the configuration and the mean of the k scores
        mean_score = np.mean(scores)
        results['hyperparameters'].append(config)
        results['scores'].append(mean_score)
        
        #Select the configuration with the highest mean score
        if mean_score > results['best_score']:
            results['best_score'] = mean_score
            results['best_hyperparameters'] = config
            
    # Return the results dictionary
    return results

if __name__ == '__main__':
    # Exemplo de teste simples se quiseres correr o script diretamente
    from si.neural_networks.neural_network import NeuralNetwork
    from si.neural_networks.layers import DenseLayer
    from si.neural_networks.activation_layer import SigmoidActivation
    
    # Criação de um dataset dummy binário para testar
    X = np.random.rand(100, 10)
    y = np.random.randint(0, 2, size=100)
    dataset = Dataset(X=X, y=y)
    
    # Instancia uma rede básica
    net = NeuralNetwork(epochs=10, batch_size=16)
    net.add(DenseLayer(5, (10,)))
    net.add(SigmoidActivation())
    net.add(DenseLayer(1))
    net.add(SigmoidActivation())
    
    # Define a grelha
    grid = {
        'learning_rate': [0.01, 0.1],
        'epochs': [10, 20]
    }
    
    print("A iniciar o Grid Search...")
    resultados = grid_search_cv(net, dataset, grid, cv=3)
    print(f"Melhor configuração: {resultados['best_hyperparameters']}")
    print(f"Melhor score: {resultados['best_score']:.4f}")