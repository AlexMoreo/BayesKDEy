from abc import ABC, abstractmethod
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from BayesianKDEy._bayeisan_kdey import BayesianKDEy
from BayesianKDEy._bayesian_mapls import BayesianMAPLS
from BayesianKDEy.commons import KDEyCLR, KDEyCLR2, KDEyCLR3
from BayesianKDEy.logit_calibration import TemperatureScalingFromLogits
from quapy.method.aggregative import CC, ACC, EMQ, DMy, KDEyML
from quapy.method.base import BaseQuantifier
from quapy.method.confidence import AggregativeBootstrap, BayesianCC


DATA_MODALITIES = ["tabular", "image"]

def get_experimental_methods(data_modality):
    assert data_modality in DATA_MODALITIES, f'unrecognized {data_modality=}, valid ones are {DATA_MODALITIES=}'

    if data_modality == 'tabular':  # uci experiments
        cls = LogisticRegression()
        cls_hyper = {
            'classifier__C': np.logspace(-4, 4, 9),
            'classifier__class_weight': ['balanced', None]
        }
    elif data_modality == 'image':
        cls = TemperatureScalingFromLogits(bias_corrected=True)  # Bias-Corrected Temperature Scaling
        cls_hyper = {}
    # hdy_hyper = {'nbins': [3, 4, 5, 8, 9, 10, 12, 14, 16, 32], **cls_hyper}
    #work well for tabular and visual (dont know about cifar100 though, launching...)
    kdey_hyper = {'bandwidth': np.logspace(-2, 0, 10), **cls_hyper}
    kdey_hyper_clr = {'bandwidth': np.logspace(-1, 1, 10), **cls_hyper}

    #yield BootsCC()
    yield BayACC(classifier=cls, hyper_parameters=cls_hyper)
    yield BayEMQ(classifier=cls, hyper_parameters=cls_hyper)
    yield BayKDEyGau(classifier=cls, hyper_parameters=kdey_hyper)
    yield BayKDEyAit(classifier=cls, hyper_parameters=kdey_hyper_clr)


# method descriptor logic
# ------------------------------------------------------------
class MethodDescriptor(ABC):
    def __init__(self,
                 name: str,
                 classifier: BaseEstimator,
                 hyper_parameters: dict,
                 ):
        self.name = name
        self.classifier = classifier
        self.hyper_parameters = hyper_parameters

    @abstractmethod
    def binary_only(self): ...

    @abstractmethod
    def surrogate_quantifier(self): ...

    def surrogate_quantifier_name(self):
        return self.surrogate_quantifier().__class__.__name__

    @abstractmethod
    def uncertainty_aware_quantifier(self, quantifier): ...

    def classifier_hyperparameters(self):
        # returns the classifier specific hyperparameters
        return {k.replace('classifier__',''): v for k,v in self.hyper_parameters.items() if k.startswith('classifier__')}

    def quantifier_hyperparameters(self):
        # returns the quantifier specific hyperparameters
        return {k: v for k,v in self.hyper_parameters.items() if not k.startswith('classifier__')}


class MulticlassMethodDescriptor(MethodDescriptor):

    def binary_only(self):
        return False


# specific methods definitions
# ------------------------------------------------------------
# ------------------------------------------------------------

# Bootstrap approaches:
# ------------------------------------------------------------
class BootsCC(MulticlassMethodDescriptor):
    def __init__(self, classifier: BaseEstimator, hyper_parameters: dict):
        super().__init__(name='BoCC', classifier=classifier, hyper_parameters=hyper_parameters)

    def surrogate_quantifier(self):
        return CC(self.classifier)

    def uncertainty_aware_quantifier(self, quantifier):
        return AggregativeBootstrap(quantifier, n_test_samples=1000, random_state=0)


# Bayesian approaches:
# ------------------------------------------------------------
class BayACC(MulticlassMethodDescriptor):
    def __init__(self, classifier: BaseEstimator, hyper_parameters: dict):
        super().__init__(name='BaACC', classifier=classifier, hyper_parameters=hyper_parameters)

    def surrogate_quantifier(self):
        return ACC(self.classifier)

    def uncertainty_aware_quantifier(self, quantifier):
        classifier = quantifier.classifier
        # despite the name, is actually a Bayesian variant of ACC
        return BayesianCC(classifier, temperature=None, mcmc_seed=0)


class BayEMQ(MulticlassMethodDescriptor):
    def __init__(self, classifier: BaseEstimator, hyper_parameters: dict):
        super().__init__(name='BaEMQ', classifier=classifier, hyper_parameters=hyper_parameters)

    def surrogate_quantifier(self):
        return EMQ(self.classifier, exact_train_prev=False, val_split=5)

    def uncertainty_aware_quantifier(self, quantifier):
        classifier = quantifier.classifier
        return BayesianMAPLS(classifier, prior='uniform', temperature=None, exact_train_prev=False)


class BayKDEyGau(MulticlassMethodDescriptor):
    def __init__(self, classifier: BaseEstimator, hyper_parameters: dict):
        super().__init__(name='BaKDEgau', classifier=classifier, hyper_parameters=hyper_parameters)

    def surrogate_quantifier(self):
        return KDEyML(self.classifier)

    def uncertainty_aware_quantifier(self, quantifier):
        classifier = quantifier.classifier
        bandwidth = quantifier.bandwidth
        return BayesianKDEy(classifier, kernel='gaussian', temperature=None, mcmc_seed=0, bandwidth=bandwidth)


class BayKDEyAit(MulticlassMethodDescriptor):
    def __init__(self, classifier: BaseEstimator, hyper_parameters: dict):
        super().__init__(name='BaKDEait', classifier=classifier, hyper_parameters=hyper_parameters)

    def surrogate_quantifier(self):
        return KDEyCLR(self.classifier)

    def uncertainty_aware_quantifier(self, quantifier):
        classifier = quantifier.classifier
        bandwidth = quantifier.bandwidth
        return BayesianKDEy(classifier, kernel='aitchison', temperature=None, mcmc_seed=0, bandwidth=bandwidth)


#
#
