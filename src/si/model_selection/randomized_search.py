import numpy as np
from typing import Callable, Dict, Any
from si.data.dataset import Dataset
from si.model_selection.split import k_fold_indices
from si.model_selection.cross_validation import build_model

def log_uniform(low: float, high: float) -> Callable:
    """
    Retorna uma função (Callable) que gera um valor aleatório de uma 
    distribuição log-uniforme sempre que for chamada.
    """
    # A função devolve um lambda (uma função anónima) que faz o cálculo
    return lambda: np.exp(np.random.uniform(np.log(low), np.log(high)))

def sample_configuration(hyperparameter_grid: Dict, rng: np.random.Generator) -> Dict[str, Any]:
    """
    Seleciona aleatoriamente um valor para cada hiperparâmetro da grelha.
    Lida com listas de opções ou com distribuições (Callables).
    """
    config = {}
    for key, value in hyperparameter_grid.items():
        if callable(value):
            # Se for uma função (como a log_uniform), chamamos a função para gerar o valor
            config[key] = value()
        else:
            # Se for uma lista/array, usamos o Generator 'rng' para escolher ao calhas
            config[key] = rng.choice(value)
    return config

def randomized_search_cv(model, 
                         dataset: Dataset, 
                         hyperparameter_grid: Dict[str, Any], 
                         scoring: Callable = None, 
                         cv: int = 5, 
                         n_iter: int = 10,
                         seed: int = None) -> Dict[str, Any]:
    """
    Executa a pesquisa aleatória (Randomized Search) com validação cruzada K-Fold.
    """
    # 1. Inicializa o Generator com a seed (nova prática recomendada do NumPy)
    rng = np.random.default_rng(seed)
    
    # Se utilizarmos o np.random global na log_uniform ou na k_fold, garantimos a seed global também:
    if seed is not None:
        np.random.seed(seed)
        
    # 2. Criar os folds apenas uma vez
    folds = k_fold_indices(dataset, cv=cv, seed=seed)
    
    # Inicializar dicionário de resultados
    results = {
        'hyperparameters': [],
        'scores': [],
        'best_hyperparameters': None,
        'best_score': -np.inf
    }
    
    # 3. Executar 'n_iter' iterações
    for _ in range(n_iter):
        # Amostrar ativamente uma nova configuração usando a nova função e o 'rng'
        config = sample_configuration(hyperparameter_grid, rng)
        
        scores = []
        
        # 4. K-fold cross validation para esta configuração
        for train_idx, test_idx in folds:
            fresh_model = build_model(model, config)
            
            train_dataset = Dataset(dataset.X[train_idx], dataset.y[train_idx])
            test_dataset = Dataset(dataset.X[test_idx], dataset.y[test_idx])
            
            fresh_model.fit(train_dataset)
            
            if scoring is not None:
                preds = fresh_model.predict(test_dataset)
                score = scoring(test_dataset.y, preds)
            else:
                score = fresh_model.score(test_dataset)
                
            scores.append(score)
            
        # 5. Guardar resultados
        mean_score = np.mean(scores)
        results['hyperparameters'].append(config)
        results['scores'].append(mean_score)
        
        if mean_score > results['best_score']:
            results['best_score'] = mean_score
            results['best_hyperparameters'] = config
            
    return results