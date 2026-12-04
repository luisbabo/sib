import os
from unittest import TestCase

import numpy as np

from datasets import DATASETS_PATH
from si.io.csv_file import read_csv
from si.model_selection.split import train_test_split
from si.models.knn_regressor import KNNRegressor


def euclidean_distance(sample: np.ndarray, X: np.ndarray) -> np.ndarray:
    """
    Distância euclidiana entre uma amostra e todas as amostras de X.
    """
    return np.sqrt(np.sum((X - sample) ** 2, axis=1))


class TestKNNRegressor(TestCase):

    def setUp(self):
        self.cpu_file = os.path.join(DATASETS_PATH, 'cpu', 'cpu.csv')
        self.dataset = read_csv(filename=self.cpu_file, sep=",", features=True, label=True)
        self.train, self.test = train_test_split(self.dataset, test_size=0.2, random_state=42)

    def test_read_cpu_dataset(self):
        self.assertEqual((209, 6), self.dataset.shape())
        self.assertTrue(self.dataset.has_label())
        self.assertEqual('perf', self.dataset.label)

    def test_knn_regressor_predict(self):
        knn = KNNRegressor(k=3, distance=euclidean_distance)
        knn.fit(self.train)
        predictions = knn.predict(self.test)

        self.assertEqual((self.test.shape()[0],), predictions.shape)
        self.assertTrue(np.all(np.isfinite(predictions)))

    def test_knn_regressor_score(self):
        knn = KNNRegressor(k=3, distance=euclidean_distance)
        knn.fit(self.train)
        score = knn.score(self.test)

        self.assertTrue(np.isfinite(score))
        self.assertGreater(score, 0)
