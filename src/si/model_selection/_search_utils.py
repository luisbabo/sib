import numpy as np
from typing import List, Tuple

def k_fold_indices(dataset, cv: int = 5, seed: int = None) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Gera os índices de treino e de teste para a validação cruzada K-Fold.
    """
    if seed is not None:
        np.random.seed(seed)
        
    n_samples = dataset.X.shape[0]
    indices = np.random.permutation(n_samples)
    folds = np.array_split(indices, cv)
    
    fold_indices = []
    for i in range(cv):
        test_idx = folds[i]
        # Junta todos os blocos que não são o bloco de teste (i) para formar o bloco de treino
        train_idx = np.concatenate([folds[j] for j in range(cv) if j != i])
        fold_indices.append((train_idx, test_idx))
        
    return fold_indices


import copy
from typing import Dict

def build_model(model, hyperparameters: Dict):
    """
    Gera um novo modelo configurado com os hiperparâmetros fornecidos.
    
    Parameters
    ----------
    model: Model ou Callable
        O modelo instanciado a afinar, ou uma função construtora que retorne um modelo.
    hyperparameters: Dict
        Dicionário com os hiperparâmetros a aplicar.
        
    Returns
    -------
    Model
        O modelo pronto a treinar.
    """
    # 1. Se o 'model' for uma função construtora (builder function)
    if callable(model):
        return model(**hyperparameters)
    
    # 2. Se o 'model' já for uma instância
    else:
        new_model = copy.deepcopy(model)
        for param, value in hyperparameters.items():
            if hasattr(new_model, param):
                setattr(new_model, param, value)
        return new_model


def cross_validation_configuration(model, dataset, hyperparameters: Dict, cv: int = 5, scoring=None, seed: int = None) -> float:
    """
    Aplica os hiperparâmetros ao modelo e avalia-o usando validação cruzada.
    """
    # Constrói o modelo usando a função build_model
    configured_model = build_model(model, hyperparameters)
    
    # Faz a validação cruzada
    scores = k_fold_cross_validation(model=configured_model, dataset=dataset, cv=cv,seed=seed,scoring=scoring)
    
    return np.mean(scores)