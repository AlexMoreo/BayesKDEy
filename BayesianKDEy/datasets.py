import inspect
from abc import ABC, abstractmethod
from functools import lru_cache

import numpy as np
from pathlib import Path
import quapy as qp
from quapy.protocol import AbstractProtocol
from tqdm import tqdm
from commons import MockClassifierFromPosteriors
from quapy.protocol import UPP
from quapy.data import LabelledCollection
from quapy.method.aggregative import EMQ
from quapy.data.datasets import LEQUA2022_SAMPLE_SIZE, LEQUA2024_SAMPLE_SIZE



def fetchVisual(modality, dataset, net, data_home='./data'):    
    MODALITY = ('features', 'predictions', 'logits')
    assert modality in MODALITY, f'unknown modality, valid ones are {MODALITY}'

    file_prefix = f'{dataset}_{net}'
    data_home = Path(data_home) / file_prefix    

    # Load training data
    train_data = np.load(data_home/f'{file_prefix}_train_out.npz')
    train_X = train_data[modality]
    train_y = train_data['targets']

    # Load validation data
    val_data = np.load(data_home/f'{file_prefix}_val_out.npz')
    val_X = val_data[modality]
    val_y = val_data['targets']

    # Load test data
    test_data = np.load(data_home/f'{file_prefix}_test_out.npz')
    test_X = test_data[modality]
    test_y = test_data['targets']

    train = LabelledCollection(train_X, train_y)
    val = LabelledCollection(val_X, val_y, classes=train.classes_)
    test = LabelledCollection(test_X, test_y, classes=train.classes_)

    def show_prev_stats(data:LabelledCollection):
        p = data.prevalence()
        return f'prevs in [{min(p)*100:.3f}%, {max(p)*100:.3f}%]'
    print(f'loaded {dataset} ({modality=}): '
          f'#train={len(train)}({show_prev_stats(train)}), '
          f'#val={len(val)}({show_prev_stats(val)}), '
          f'#test={len(test)}({show_prev_stats(test)}), '
          f'#features={train_X.shape[1]}, '
          f'#classes={len(set(train_y))}')

    return train, val, test


def fetchMNIST(modality, data_home='./data'):
    return fetchVisual(modality, dataset='mnist', net='basiccnn', data_home=data_home)

def fetchCIFAR100coarse(modality, data_home='./data'):
    return fetchVisual(modality, dataset='cifar100coarse', net='resnet18', data_home=data_home)

def fetchCIFAR100(modality, data_home='./data'):
    return fetchVisual(modality, dataset='cifar100', net='resnet18', data_home=data_home)

def fetchCIFAR10(modality, data_home='./data'):
    return fetchVisual(modality, dataset='cifar10', net='resnet18', data_home=data_home)

def fetchFashionMNIST(modality, data_home='./data'):
    return fetchVisual(modality, dataset='fashionmnist', net='basiccnn', data_home=data_home)
                       
def fetchSVHN(modality, data_home='./data'):
    return fetchVisual(modality, dataset='svhn', net='resnet18', data_home=data_home)



class DatasetHandler(ABC):

    def __init__(self, name):
        self.name = name

    @classmethod
    def get_defaults(cls):
        sig = inspect.signature(cls.__init__)

        defaults = {
            name: param.default
            for name, param in sig.parameters.items()
            if param.default is not inspect.Parameter.empty
        }

        return defaults

    @abstractmethod
    def get_training(self): ...

    @abstractmethod
    def get_train_testprot_for_eval(self): ...

    @abstractmethod
    def get_train_valprot_for_modsel(self): ...

    @classmethod
    @abstractmethod
    def get_datasets(cls): ...

    @classmethod
    def iter(cls, **kwargs):
        for name in cls.get_datasets():
            yield cls(name, **kwargs)

    def __repr__(self):
        return f'{self.__class__.__name__}({self.name})'

    @classmethod
    @abstractmethod
    def is_binary(self):  ...

    @classmethod
    @abstractmethod
    def data_modality(cls):  ...


class VisualDataHandler(DatasetHandler):

    def __init__(self, name, n_val_samples=100, n_test_samples=100, sample_size=500, random_state=0):
        # mode features : feature-based, the idea is to learn a LogisticRegression on top
        # mode predictions : posterior probabilities
        # assert modality in ['features', 'predictions'], f'unknown {modality=}'
        super().__init__(name=name)
        modality = 'predictions'
        if name.endswith('-f'):
            modality = 'features'
        elif name.endswith('-l'):
            modality = 'logits'
        self.modality = modality
        self.n_val_samples = n_val_samples
        self.n_test_samples = n_test_samples
        self.sample_size = sample_size
        self.random_state = random_state

    @lru_cache(maxsize=None)
    def dataset(self):
        name = self.name.lower()
        name = name.replace('-f', '')
        name = name.replace('-l', '')

        if name=='mnist':
            data = fetchMNIST(modality=self.modality)
        # elif name=='cifar100coarse':
        #     data = fetchCIFAR100coarse(modality=self.modality)
        elif name=='cifar100':
            data = fetchCIFAR100(modality=self.modality)
        elif name=='cifar10':
            data = fetchCIFAR10(modality=self.modality)
        elif name=='fashionmnist':
            data = fetchFashionMNIST(modality=self.modality)
        elif name=='svhn':
            data = fetchSVHN(modality=self.modality)
        else:
            raise ValueError(f'unknown dataset {name}')

        # the training set was used to extract features;
        # we use the validation portion as a training set for quantifiers
        net_train, val, test = data
        train, val = val.split_stratified(train_prop=0.6, random_state=self.random_state)
        return train, val, test

    def get_training(self):
        train, val, test = self.dataset()
        return train

    def get_validation(self):
        train, val, test = self.dataset()
        return val

    def get_train_testprot_for_eval(self):
        train, val, test = self.dataset()
        test_prot = UPP(test, sample_size=self.sample_size, repeats=self.n_test_samples, random_state=self.random_state)
        return train+val, test_prot

    def get_train_valprot_for_modsel(self):
        train, val, test = self.dataset()
        val_prot = UPP(val, sample_size=self.sample_size, repeats=self.n_val_samples, random_state=self.random_state)
        return train, val_prot

    @classmethod
    def get_datasets(cls):
        datasets = ['cifar10', 'mnist', 'fashionmnist', 'svhn'] #+ ['cifar100coarse', 'cifar100']
        # datasets_feat = [f'{d}-f' for d in datasets]
        datasets_feat = [f'{d}-l' for d in datasets]
        return datasets_feat # + datasets

    @classmethod
    def iter(cls, **kwargs):
        for name in cls.get_datasets():
            yield cls(name, **kwargs)

    def __repr__(self):
        return f'{self.name}'

    @classmethod
    def is_binary(self):
        return False

    @classmethod
    def data_modality(self):
        return 'image'


class CIFAR100Handler(VisualDataHandler):
    def __init__(self, name, n_val_samples=100, n_test_samples=100, sample_size=2000, random_state=0):
        super().__init__(name=name, n_val_samples=n_val_samples, n_test_samples=n_test_samples, sample_size=sample_size, random_state=random_state)

    @classmethod
    def get_datasets(cls):
        datasets = ['cifar100']
        # datasets_feat = [f'{d}-f' for d in datasets]
        datasets_feat = [f'{d}-l' for d in datasets]
        return datasets_feat # + datasets


class MaxIterProtocol(AbstractProtocol):
    def __init__(self, protocol: AbstractProtocol, max_iter=None):
        self.protocol = protocol
        self.max_iter = max_iter

    def __call__(self):
        iter = self.max_iter
        for x in self.protocol():
            yield x
            if iter is not None:
                iter -= 1
                if iter == 0:
                    return

    def total(self):
        total_prot = self.protocol.total()
        if self.max_iter is None:
            return total_prot
        return min(total_prot, self.max_iter)


class StandardizeProtocol(AbstractProtocol):
    def __init__(self, protocol: AbstractProtocol, means:np.ndarray, stds:np.ndarray, eps=1e-12):
        self.protocol = protocol
        self.means = means
        self.safe_stds = np.where(stds > eps, stds, 1.0)
    

    def __call__(self):
        for covs, outs in self.protocol():
            covs = (covs - self.means) / self.safe_stds
            yield covs, outs

    def total(self):
        return self.protocol.total()


class CachedProtocol(AbstractProtocol):
    def __init__(self, protocol: AbstractProtocol):
        self.protocol = protocol
        self.cache = []
        for item in tqdm(self.protocol(), total=self.protocol.total(), desc='caching protocol'):
            self.cache.append(item)

    def __call__(self):
        for item in self.cache:
            yield item

    def total(self):
        return len(self.cache)


# LeQua multiclass tasks
class LeQuaHandler(DatasetHandler):

    DATASETS = ['LeQua2022-T1A', 'LeQua2022-T1B', 'LeQua2024-T1', 'LeQua2024-T2'] 
    #DATASETS = ['LeQua2022-T1B', 'LeQua2024-T2']

    def __init__(self, name, max_val_samples=100, max_test_samples=100):
        super().__init__(name)        

        lequaYear, task = name.split('-')
        assert lequaYear in ['LeQua2022', 'LeQua2024'], 'unrecognized LeQua task'
        self.sample_size = LEQUA2022_SAMPLE_SIZE[task] if lequaYear=='LeQua2022' else LEQUA2024_SAMPLE_SIZE[task]
        self.max_val_samples = max_val_samples
        self.max_test_samples = max_test_samples

    def get_training(self):
        training = self.dataset()[0]
        return training

    def get_train_testprot_for_eval(self):
        training, _, test_generator = self.dataset()
        test_generator = MaxIterProtocol(test_generator, max_iter=self.max_test_samples)
        return training, test_generator

    def get_train_valprot_for_modsel(self):
        training, val_generator, _ = self.dataset()
        val_generator = MaxIterProtocol(val_generator, max_iter=self.max_val_samples)
        val_generator = CachedProtocol(val_generator)
        return training, val_generator

    @lru_cache(maxsize=None)
    def dataset(self):
        if self.name in ['LeQua2022-T1A']:
            train, val_gen, test_gen = qp.datasets.fetch_lequa2022(task='T1A')
        elif self.name in ['LeQua2022-T1B']:
            train, val_gen, test_gen = qp.datasets.fetch_lequa2022(task='T1B')
        elif self.name in ['LeQua2024-T1']:
            train, val_gen, test_gen = qp.datasets.fetch_lequa2024(task='T1')
        elif self.name in ['LeQua2024-T2']:
            train, val_gen, test_gen = qp.datasets.fetch_lequa2024(task='T2')
        else:
            raise ValueError(f'unexpected dataset name {self.name}; valid ones are {self.DATASETS}')
        return train, val_gen, test_gen

    def __repr__(self):
        return self.name

    @classmethod
    def iter(cls):
        for name in cls.DATASETS:
            yield cls(name)

    @classmethod
    def is_binary(self):
        return False

    @classmethod
    def get_datasets(cls):
        return cls.DATASETS

    @classmethod
    def data_modality(cls):
        return 'text'


class TwitterHandler(DatasetHandler):

    DATASETS = qp.datasets.TWITTER_SENTIMENT_DATASETS_TEST

    def __init__(self, name, sample_size=100, n_val_samples=100, n_test_samples=100, min_df=5, random_state=0):
        super().__init__(name)
        self.sample_size = sample_size
        self.n_val_samples = n_val_samples
        self.n_test_samples = n_test_samples
        self.min_df = min_df
        self.random_state = random_state

    def get_training(self):
        dataset_mod_sel, dataset_eval = self.dataset()
        return dataset_eval.training

    def get_train_testprot_for_eval(self):
        _, dataset_eval = self.dataset()
        train, test = dataset_eval.train_test
        test_prot = UPP(test, sample_size=self.sample_size, repeats=self.n_test_samples, random_state=self.random_state)
        return train, test_prot

    def get_train_valprot_for_modsel(self):
        dataset_mod_sel, _ = self.dataset()
        train, val = dataset_mod_sel.train_test
        val_prot = UPP(val, sample_size=self.sample_size, repeats=self.n_val_samples, random_state=self.random_state)
        return train, val_prot

    @lru_cache(maxsize=None)
    def dataset(self):
        if self.name in TwitterHandler.DATASETS:
            dataset_mod_sel = qp.datasets.fetch_twitter(self.name, for_model_selection=True, min_df=self.min_df, pickle=True)
            dataset_eval = qp.datasets.fetch_twitter(self.name, for_model_selection=False, min_df=self.min_df, pickle=True)            
        else:
            raise ValueError(f'unexpected dataset name {self.name}; valid ones are {self.DATASETS}')
        return dataset_mod_sel, dataset_eval

    def __repr__(self):
        return self.name

    @classmethod
    def iter(cls):
        for name in cls.DATASETS:
            yield cls(name)

    @classmethod
    def is_binary(self):
        return False

    @classmethod
    def get_datasets(cls):
        return cls.DATASETS

    @classmethod
    def data_modality(cls):
        return 'text'


class UCIDatasetHandler(DatasetHandler, ABC):
    DATASETS = []

    def __init__(self, name, n_val_samples, n_test_samples, sample_size, random_state):
        super().__init__(name=name)
        self.sample_size = sample_size
        self.n_val_samples = n_val_samples
        self.n_test_samples = n_test_samples
        self.random_state = random_state

    def get_training(self):
        return self.dataset().training

    def get_train_testprot_for_eval(self):
        training, test = self.dataset().train_test
        test_generator = qp.protocol.UPP(test, sample_size=self.sample_size, repeats=self.n_test_samples,
                                         random_state=self.random_state)
        return training, test_generator

    def get_train_valprot_for_modsel(self):
        training = self.dataset().training
        training, val = training.split_stratified(train_prop=0.6, random_state=self.random_state)
        val_generator = qp.protocol.UPP(val, sample_size=self.sample_size, repeats=self.n_val_samples,
                                        random_state=self.random_state)
        return training, val_generator

    @classmethod
    def get_datasets(cls):
        return cls.DATASETS

    @classmethod
    def iter(cls):
        for name in cls.DATASETS:
            yield cls(name)

    @classmethod
    def data_modality(cls):
        return 'tabular'


class UCIMulticlassHandler(UCIDatasetHandler):

    DATASETS = sorted([d for d in qp.datasets.UCI_MULTICLASS_DATASETS if d not in frozenset(['hcv', 'poker_hand'])])

    def __init__(self, name, n_val_samples=100, n_test_samples=100, sample_size=1000, random_state=0):
        super().__init__(name, n_val_samples, n_test_samples, sample_size, random_state)

    @lru_cache(maxsize=None)
    def dataset(self):
        return qp.datasets.fetch_UCIMulticlassDataset(self.name, min_class_support=0.01)

    def __repr__(self):
        return f'{self.name}(UCI-multiclass)'

    @classmethod
    def is_binary(self):
        return False



"""
class UCIMulticlassSmallHandler(UCIMulticlassHandler):

    DATASETS = ['mhr-red', 'phishing-red', 'cmc-red', 'yeast-red', 'obesity-red', 'image_seg-red', 'molecular-red', 'abalone-red']

    @lru_cache(maxsize=None)
    def dataset(self):
        real_name = self.name.replace('-red', '')
        dataset = qp.datasets.fetch_UCIMulticlassDataset(real_name, min_class_support=0.01)
        training, test = dataset.train_test
        proper_training, val = training.split_stratified(train_prop=0.6, random_state=self.random_state)
        return proper_training, val, test


    def get_training(self):
        training, val, test = self.dataset()
        return training

    def get_train_testprot_for_eval(self):
        training, val, test = self.dataset()
        test_generator = qp.protocol.UPP(test, sample_size=self.sample_size, repeats=self.n_test_samples,
                                         random_state=self.random_state)
        return training, test_generator

    def get_train_valprot_for_modsel(self):
        training, val, test = self.dataset()
        val_generator = qp.protocol.UPP(val, sample_size=self.sample_size, repeats=self.n_val_samples,
                                        random_state=self.random_state)
        return training, val_generator
"""


class UCIBinaryHandler(DatasetHandler):

    DATASETS = qp.datasets.UCI_BINARY_DATASETS.copy()

    def __init__(self, name, n_val_samples=100, n_test_samples=100, sample_size=500, random_state=0):
        super().__init__(name, n_val_samples, n_test_samples, sample_size, random_state)

    @lru_cache(maxsize=None)
    def dataset(self):
        return qp.datasets.fetch_UCIBinaryDataset(self.name)

    def __repr__(self):
        return f'{self.name}(UCI-binary)'


    @classmethod
    def is_binary(self):
        return True


if __name__ == '__main__':
    train, val, test = fetchMNIST(modality='predictions')
    cls = MockClassifierFromPosteriors()
    cls.fit(*train.Xy)
    # q = KDEyML(classifier=cls, fit_classifier=False)
    # q = PACC(classifier=cls, fit_classifier=False)
    q = EMQ(classifier=cls, fit_classifier=False)
    q.fit(*val.Xy)
    test_prot = UPP(test, repeats=100, sample_size=500)
    report = qp.evaluation.evaluation_report(q, test_prot, verbose=True)
    print(report.mean(numeric_only=True))