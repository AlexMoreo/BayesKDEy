from pathlib import Path

from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from copy import deepcopy as cp

from sklearn.model_selection import GridSearchCV

import quapy as qp
from BayesianKDEy.commons import KDEyReduce
from BayesianKDEy.methods import get_experimental_methods, MethodDescriptor
from _bayeisan_kdey import BayesianKDEy
from _bayesian_mapls import BayesianMAPLS
from commons import experiment_path, KDEyCLR, RESULT_DIR, MockClassifierFromPosteriors, KDEyScaledB, KDEyFresh
# import datasets
from datasets import LeQuaHandler, UCIMulticlassHandler, DatasetHandler, VisualDataHandler, CIFAR100Handler
from temperature_calibration import temp_calibration
from build.lib.quapy.data import LabelledCollection
from quapy.method.aggregative import DistributionMatchingY as DMy, AggregativeQuantifier, EMQ, CC
from quapy.model_selection import GridSearchQ
from quapy.data import Dataset
from quapy.method.confidence import BayesianCC, AggregativeBootstrap
from quapy.method.aggregative import KDEyML, ACC
from quapy.protocol import UPP
import numpy as np
from tqdm import tqdm
from collections import defaultdict
from time import time



def model_selection_quantif_oriented(dataset: DatasetHandler, point_quantifier: AggregativeQuantifier, grid: dict):
    with qp.util.temp_seed(0):
        point_quantifier = cp(point_quantifier)
        print(f'performing model selection for {point_quantifier.__class__.__name__} with grid {grid}')
        # model selection
        if len(grid)>0:
            train, val_prot = dataset.get_train_valprot_for_modsel()
            mod_sel = GridSearchQ(
                model=point_quantifier,
                param_grid=grid,
                protocol=val_prot,
                refit=False,
                n_jobs=-1,
                verbose=True
            ).fit(*train.Xy)
            best_params = mod_sel.best_params_
            all_params = mod_sel.param_scores_
        else:
            best_params = {}
            all_params = {}

        return best_params, all_params


def model_selection_classifier(dataset: DatasetHandler, classifier: BaseEstimator, grid: dict):
    with qp.util.temp_seed(0):
        print(f'performing model selection for {classifier.__class__.__name__} with grid {grid}')
        # model selection
        if len(grid)>0:
            train = dataset.get_training()
            mod_sel = GridSearchCV(
                classifier,
                param_grid=grid,
                scoring='neg_brier_score',
                cv=5,
                # verbose=10,
                n_jobs=-1
            )
            mod_sel.fit(*train.Xy)
            best_params = mod_sel.best_params_
        else:
            best_params = {}

        return best_params


def temperature_calibration(dataset: DatasetHandler, uncertainty_quantifier):
    temperature = None
    if hasattr(uncertainty_quantifier, 'temperature'): 
        if uncertainty_quantifier.temperature is None:
            print('calibrating temperature')
            train, val_prot = dataset.get_train_valprot_for_modsel()
            temp_grid=[1., .5, 1.5, 2., 5., 10., 100., 1000.]
            temperature = temp_calibration(uncertainty_quantifier, train, val_prot, temp_grid=temp_grid, n_jobs=-1, amplitude_threshold=1., criterion='winkler')
            uncertainty_quantifier.temperature = temperature
        else:
            temperature = uncertainty_quantifier.temperature
    return temperature
    

def experiment(dataset: DatasetHandler, method: MethodDescriptor, hyper_quant_path: Path, hyper_cls_path: Path):

    with qp.util.temp_seed(0):
        # model selection: classification-related hyperparameters
        classifier_hyper = method.classifier_hyperparameters()
        best_hyperparams_cls = qp.util.pickled_resource(
            hyper_cls_path, model_selection_classifier, dataset, method.new_surrogate_classifier(), classifier_hyper
        )
        print(f'{best_hyperparams_cls=}')
        optim_classifier = method.new_surrogate_classifier().set_params(**best_hyperparams_cls)

        # model selection: quantification-related hyperparameters
        quantifier_hyper = method.quantifier_hyperparameters()
        point_quantifier = method.surrogate_quantifier(optim_classifier)
        best_hyperparams_quant, _ = qp.util.pickled_resource(
            hyper_quant_path, model_selection_quantif_oriented, dataset, point_quantifier, quantifier_hyper
        )
        print(f'{best_hyperparams_quant=}')
        optim_quantifier = method.surrogate_quantifier(optim_classifier).set_params(**best_hyperparams_quant)

        t_init = time()
        uncertainty_quantifier = method.uncertainty_aware_quantifier(optim_quantifier)
        temperature = temperature_calibration(dataset, uncertainty_quantifier)
        training, test_generator = dataset.get_train_testprot_for_eval()
        uncertainty_quantifier.fit(*training.Xy)
        tr_time = time() - t_init

        # test
        train_prevalence = training.prevalence()
        results = defaultdict(list)
        pbar = tqdm(enumerate(test_generator()), total=test_generator.total())
        for i, (sample_X, true_prevalence) in pbar:
            t_init = time()
            point_estimate, region = uncertainty_quantifier.predict_conf(sample_X)
            ttime = time()-t_init

            results['true-prevs'].append(true_prevalence)
            results['point-estim'].append(point_estimate)
            results['shift'].append(qp.error.ae(true_prevalence, train_prevalence))
            results['ae'].append(qp.error.ae(prevs_true=true_prevalence, prevs_hat=point_estimate))
            results['rae'].append(qp.error.rae(prevs_true=true_prevalence, prevs_hat=point_estimate))
            results['sre'].append(qp.error.sre(prevs_true=true_prevalence, prevs_hat=point_estimate, prevs_train=train_prevalence))
            results['coverage'].append(region.coverage(true_prevalence))
            results['amplitude'].append(region.montecarlo_proportion(n_trials=50_000))
            results['test-time'].append(ttime)
            results['samples'].append(region.samples)

            pbar.set_description(
                f'{method.name} '
                f'MAE={np.mean(results["ae"]):.5f} '
                f'W={np.mean(results["sre"]):.5f} '
                f'Cov={np.mean(results["coverage"]):.5f} '
                f'AMP={np.mean(results["amplitude"]):.5f}'
            )

        report = {
            'optim_hyper': best_hyperparams_quant,
            'train_time': tr_time,
            'train-prev': train_prevalence,
            'results': {k:np.asarray(v) for k,v in results.items()},
            'temperature': temperature
        }

        return report


if __name__ == '__main__':

    result_dir = RESULT_DIR

    for data_handler in [VisualDataHandler]:#, CIFAR100Handler, UCIMulticlassHandler, LeQuaHandler, VisualDataHandler, CIFAR100Handler]:
        for dataset in data_handler.iter():
            # if dataset.name not in ['cifar100coarse-l']: continue

            qp.environ['SAMPLE_SIZE'] = dataset.sample_size
            print(f'dataset={dataset.name}')

            problem_type = 'binary' if dataset.is_binary() else 'multiclass'

            for method in get_experimental_methods():
                # skip combination?
                if method.binary_only() and not dataset.is_binary():
                    continue

                result_path = experiment_path(result_dir / problem_type, dataset.name, method.name)
                hyper_quant_path  = experiment_path(result_dir / 'hyperparams' / 'quantifier' / problem_type, dataset.name, method.surrogate_quantifier_name())
                hyper_cls_path = experiment_path(result_dir / 'hyperparams' / 'classifier' / problem_type, dataset.name, method.surrogate_classifier_name())

                report = qp.util.pickled_resource(
                    result_path, experiment, dataset, method, hyper_quant_path, hyper_cls_path
                )

                print(f'dataset={dataset.name}, '
                      f'method={method.name}: '
                      f'mae={report["results"]["ae"].mean():.5f}, '
                      f'W={report["results"]["sre"].mean():.5f}, '
                      f'coverage={report["results"]["coverage"].mean():.5f}, '
                      f'amplitude={report["results"]["amplitude"].mean():.5f}, ')




