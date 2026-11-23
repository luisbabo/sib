import numpy as np
import copy
from si.data.dataset import Dataset
from typing import Dict

def k_fold_cross_validation(model, dataset: Dataset, cv: int = 5, seed: int = None, scoring=None) -> list:
    """
    Executa a validação cruzada k-fold num modelo.
    """
    if seed is not None:
        np.random.seed(seed)
        
    scores = []
    n_samples = dataset.X.shape[0]
    indices = np.random.permutation(n_samples)
    folds = np.array_split(indices, cv)
    
    for i in range(cv):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(cv) if j != i])
        
        train_dataset = Dataset(dataset.X[train_idx], dataset.y[train_idx])
        test_dataset = Dataset(dataset.X[test_idx], dataset.y[test_idx])
        
        current_model = copy.deepcopy(model)
        current_model.fit(train_dataset)
        
        # Usa o scoring personalizado se fornecido, senão usa o método score do modelo
        if scoring is not None:
            predictions = current_model.predict(test_dataset)
            score = scoring(test_dataset.y, predictions)
        else:
            score = current_model.score(test_dataset)
            
        scores.append(score)
        
    return scores

def build_model(model, hyperparameters: Dict):
    """
    Gera um novo modelo configurado com os hiperparâmetros fornecidos.
    """
    if callable(model):
        return model(**hyperparameters)
    else:
        new_model = copy.deepcopy(model)
        for param, value in hyperparameters.items():
            if hasattr(new_model, param):
                setattr(new_model, param, value)
        return new_model