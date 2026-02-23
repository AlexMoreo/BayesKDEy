import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils.multiclass import unique_labels
from sklearn.preprocessing import LabelEncoder
from abstention.calibration import NoBiasVectorScaling, TempScaling, VectorScaling


class TemperatureScalingFromLogits(BaseEstimator, ClassifierMixin):
    def __init__(self, bias_corrected=False, verbose=False):
        self.bias_corrected = bias_corrected
        self.verbose = verbose

    def fit(self, X, y):
        # X are logits
        X, y = check_X_y(X, y)

        self.label_encoder_ = LabelEncoder()
        y_enc = self.label_encoder_.fit_transform(y)
        self.classes_ = self.label_encoder_.classes_

        n_classes = len(self.classes_)
        logits_dim = X.shape[1]
        assert n_classes == logits_dim, \
            f'mismatch between the number of classes ({n_classes}) and the dimensionality of the logits ({logits_dim})'

        self.calibrator = TempScaling(verbose=self.verbose, bias_positions='all' if self.bias_corrected else [])
        self.calibraion_function = self.calibrator(X, np.eye(n_classes)[y])

        return self

    def predict_proba(self, X):
        posteriors = self.calibraion_function(X)
        return posteriors

    def predict(self, X):
        return self.label_encoder_.inverse_transform(np.argmax(X, axis=1))


if __name__ == '__main__':
    from sklearn.datasets import make_classification
    from sklearn.model_selection import cross_val_score

    X = np.random.randn(100, 5)
    y = np.random.randint(5, size=(100))

    clf = TemperatureScalingFromLogits()
    print(cross_val_score(clf, X, y, cv=5))

