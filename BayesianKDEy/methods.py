from abc import ABC, abstractmethod
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from BayesianKDEy._bayeisan_kdey import BayesianKDEy
from BayesianKDEy._bayesian_mapls import BayesianMAPLS
from BayesianKDEy.commons import KDEyCLR, KDEyCLRShrink, KDEyCLRShrink2
from BayesianKDEy.logit_calibration import TemperatureScalingFromLogits
from quapy.method.aggregative import CC, PCC, ACC, EMQ, DMy, KDEyML
from quapy.method.base import BaseQuantifier
from quapy.classification.calibration import BCTSCalibration
from quapy.method.confidence import AggregativeBootstrap, BayesianCC


DATA_MODALITIES = ["tabular", "image", "text"]

def get_experimental_methods(data_modality):
    assert data_modality in DATA_MODALITIES, f'unrecognized {data_modality=}, valid ones are {DATA_MODALITIES=}'

    if data_modality == 'tabular':  # uci experiments
        cls = LogisticRegression
        cls_hyper = {
            'classifier__C': np.logspace(-4, 4, 9),
            'classifier__class_weight': ['balanced', None]
        }
    elif data_modality == 'image':
        cls = lambda : TemperatureScalingFromLogits(bias_corrected=True)  # Bias-Corrected Temperature Scaling
        cls_hyper = {}
    elif data_modality == 'text':
        cls = LogisticRegression
        cls_hyper = {
            'classifier__C': np.logspace(-4, 4, 9),
            'classifier__class_weight': ['balanced', None]
        }
        

    # hdy_hyper = {'nbins': [3, 4, 5, 8, 9, 10, 12, 14, 16, 32], **cls_hyper}
    kdey_hyper = {'bandwidth': np.logspace(-2, 0, 10), **cls_hyper}
    kdey_hyper_clr = {'bandwidth': np.logspace(-1, 1, 10), **cls_hyper}    
    #kdey_hyper_clr_shrink = {'shrinkage':[0, 0.25, 0.5, 0.75, 0.9, 0.99], **kdey_hyper_clr}    
    kdey_hyper_clr_shrink2 = {'shrinkage':[0.001, 0.25, 0.5, 0.75, 0.9, 0.999], **kdey_hyper_clr}    
    #kdey_hyper_clr_shrink2 = {'shrinkage':[0.001, 0.999], **kdey_hyper_clr}    
    #kdey_hyper_clr = {'bandwidth': np.linspace(1.5, 3, 20), **cls_hyper}
    #kdey_hyper_clr = {'bandwidth': ['scott', 'silverman'], **cls_hyper}

    yield BootsCC(classifier=cls(), hyper_parameters=cls_hyper)
    yield BootsPCC(classifier=cls(), hyper_parameters=cls_hyper)
    #yield BayACC(classifier=cls(), hyper_parameters=cls_hyper, name_posfix='Tw')
    yield BayACC(classifier=cls(), hyper_parameters=cls_hyper, temp_cal=False)    
    #yield BayEMQ(classifier=cls(), hyper_parameters=cls_hyper, name_posfix='Tw')
    yield BayEMQ(classifier=cls(), hyper_parameters=cls_hyper, temp_cal=False)
    #yield BayKDEyGau(classifier=cls(), hyper_parameters=kdey_hyper, name_posfix='Tw')
    # the "new" posfix is because a change in the uniform prior was implemented (from log-normal prior to purely uniform)
    yield BayKDEyGau(classifier=cls(), hyper_parameters=kdey_hyper, temp_cal=False, name_posfix='new')
    #yield BayKDEyAit(classifier=cls(), hyper_parameters=kdey_hyper_clr, name_posfix='Tw')
    #yield BayKDEyAit(classifier=cls(), hyper_parameters=kdey_hyper_clr, temp_cal=False, name_posfix='new')

    #yield BayKDEyAitShrink(classifier=cls(), hyper_parameters=kdey_hyper_clr_shrink, temp_cal=False)
    #yield BayKDEyAitShrink(classifier=cls(), hyper_parameters=kdey_hyper_clr_shrink, name_posfix="Tw")
    yield BayKDEyAitShrink2(classifier=cls(), hyper_parameters=kdey_hyper_clr_shrink2, temp_cal=False)
    #yield BayKDEyAitShrink2(classifier=cls(), hyper_parameters=kdey_hyper_clr_shrink2, name_posfix="Tw")



# method descriptor logic
# ------------------------------------------------------------
class MethodDescriptor(ABC):
    def __init__(self,
                 name: str,
                 classifier: BaseEstimator,
                 hyper_parameters: dict,
                 temp_cal: bool=True,
                 name_posfix=''
                 ):
        self.name = name + ("" if temp_cal else "T1") + name_posfix
        self.classifier = classifier
        self.hyper_parameters = hyper_parameters
        self.temp_cal = temp_cal

    @abstractmethod
    def binary_only(self): ...

    @abstractmethod
    def surrogate_quantifier(self): ...

    def surrogate_quantifier_name(self):
        return self.surrogate_quantifier().__class__.__name__

    @abstractmethod
    def uncertainty_aware_quantifier(self, quantifier, alpha): ...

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

    def uncertainty_aware_quantifier(self, quantifier, alpha=None):
        if alpha is not None:
            print('warning: alpha has no effect on bootstrap methods')
        return AggregativeBootstrap(quantifier, n_test_samples=1000, random_state=0)


class BootsPCC(MulticlassMethodDescriptor):
    def __init__(self, classifier: BaseEstimator, hyper_parameters: dict):
        assert hasattr(classifier, 'predict_proba'), 'the classifier is not probabilistic'
        super().__init__(name='BoPCC', classifier=classifier, hyper_parameters=hyper_parameters)

    def surrogate_quantifier(self):
        return PCC(self.classifier)

    def uncertainty_aware_quantifier(self, quantifier, alpha=None):
        if alpha is not None:
            print('warning: alpha has no effect on bootstrap methods')
        return AggregativeBootstrap(quantifier, n_test_samples=1000, random_state=0)


# Bayesian approaches:
# ------------------------------------------------------------
class BayACC(MulticlassMethodDescriptor):
    def __init__(self, classifier: BaseEstimator, hyper_parameters: dict, temp_cal=True, name_posfix=''):
        super().__init__(name='BaACC', classifier=classifier, hyper_parameters=hyper_parameters, temp_cal=temp_cal, name_posfix=name_posfix)

    def surrogate_quantifier(self):
        return ACC(self.classifier)

    def uncertainty_aware_quantifier(self, quantifier, alpha):
        classifier = quantifier.classifier
        # despite the name, is actually a Bayesian variant of ACC
        return BayesianCC(classifier, temperature=None if self.temp_cal else 1., mcmc_seed=0, prior=alpha)


class BayEMQ(MulticlassMethodDescriptor):
    def __init__(self, classifier: BaseEstimator, hyper_parameters: dict, temp_cal=True, name_posfix=''):
        super().__init__(name='BaEMQ', classifier=classifier, hyper_parameters=hyper_parameters, temp_cal=temp_cal, name_posfix=name_posfix)

    def surrogate_quantifier(self):
        return EMQ(self.classifier, exact_train_prev=False, val_split=5)

    def uncertainty_aware_quantifier(self, quantifier, alpha):
        classifier = quantifier.classifier
        return BayesianMAPLS(classifier, temperature=None if self.temp_cal else 1., exact_train_prev=False, prior=alpha)


class BayKDEyGau(MulticlassMethodDescriptor):
    def __init__(self, classifier: BaseEstimator, hyper_parameters: dict, temp_cal=True, name_posfix=''):
        super().__init__(name='BaKDEgau', classifier=classifier, hyper_parameters=hyper_parameters, temp_cal=temp_cal, name_posfix=name_posfix)

    def surrogate_quantifier(self):
        return KDEyML(self.classifier)

    def uncertainty_aware_quantifier(self, quantifier, alpha):
        classifier = quantifier.classifier
        bandwidth = quantifier.bandwidth
        return BayesianKDEy(classifier, kernel='gaussian', temperature=None if self.temp_cal else 1., mcmc_seed=0, bandwidth=bandwidth, prior=alpha)


class BayKDEyAit(MulticlassMethodDescriptor):
    def __init__(self, classifier: BaseEstimator, hyper_parameters: dict, temp_cal=True, name_posfix=''):
        super().__init__(name='BaKDEait', classifier=classifier, hyper_parameters=hyper_parameters, temp_cal=temp_cal, name_posfix=name_posfix)

    def surrogate_quantifier(self):
        return KDEyCLR(self.classifier)        

    def uncertainty_aware_quantifier(self, quantifier, alpha):
        classifier = quantifier.classifier
        bandwidth = quantifier.bandwidth
        return BayesianKDEy(classifier, kernel='aitchison', temperature=None if self.temp_cal else 1., mcmc_seed=0, bandwidth=bandwidth, prior=alpha)


"""
class BayKDEyAitShrink(MulticlassMethodDescriptor):
    def __init__(self, classifier: BaseEstimator, hyper_parameters: dict, temp_cal=True, name_posfix=''):
        super().__init__(name='BaKDEaitShrink', classifier=classifier, hyper_parameters=hyper_parameters, temp_cal=temp_cal, name_posfix=name_posfix)

    def surrogate_quantifier(self):
        return KDEyCLRShrink(self.classifier)        
    
    def uncertainty_aware_quantifier(self, quantifier):
        classifier = quantifier.classifier
        bandwidth = quantifier.bandwidth
        shrinkage = quantifier.shrinkage
        return BayesianKDEy(classifier, kernel='aitchison', bandwidth=bandwidth, shrinkage=shrinkage, temperature=None if self.temp_cal else 1., mcmc_seed=0)
"""


class BayKDEyAitShrink2(MulticlassMethodDescriptor):
    def __init__(self, classifier: BaseEstimator, hyper_parameters: dict, temp_cal=True, name_posfix=''):
        super().__init__(name='BaKDEaitShrink2', classifier=classifier, hyper_parameters=hyper_parameters, temp_cal=temp_cal, name_posfix=name_posfix)

    def surrogate_quantifier(self):
        return KDEyCLRShrink2(self.classifier)        
    
    def uncertainty_aware_quantifier(self, quantifier, alpha):
        classifier = quantifier.classifier
        bandwidth = quantifier.bandwidth
        shrinkage = quantifier.shrinkage
        return BayesianKDEy(classifier, kernel='aitchison', bandwidth=bandwidth, shrinkage=shrinkage, temperature=None if self.temp_cal else 1., mcmc_seed=0, prior=alpha)



