import os.path
from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression
from copy import deepcopy as cp
import quapy as qp
from BayesianKDEy.full_experiments import model_selection
from BayesianKDEy.methods import get_experimental_methods
from _bayeisan_kdey import BayesianKDEy
from _bayesian_mapls import BayesianMAPLS
from commons import experiment_path, KDEyCLR, MockClassifierFromPosteriors
# import datasets
from datasets import LeQuaHandler, UCIMulticlassHandler, DatasetHandler, VisualDataHandler, CIFAR100Handler, TwitterHandler, UCIMulticlassSmallHandler
from quapy.method.confidence import ConfidenceIntervals
from temperature_calibration import temp_calibration
from quapy.method.aggregative import DistributionMatchingY as DMy, AggregativeQuantifier, EMQ, CC
from quapy.model_selection import GridSearchQ
from quapy.data import Dataset, LabelledCollection
from quapy.method.confidence import BayesianCC, AggregativeBootstrap
from quapy.method.aggregative import KDEyML, ACC
from quapy.protocol import UPP
import numpy as np
from tqdm import tqdm
from collections import defaultdict
from time import time



def experiment(dataset: DatasetHandler,
               point_quantifier: AggregativeQuantifier,
               method_name: str,
               grid: dict,
               hyper_choice_path: Path):

    with qp.util.temp_seed(0):
        # model selection
        best_hyperparams_quant, hyper_scores = qp.util.pickled_resource(
            hyper_choice_path, model_selection, dataset, cp(point_quantifier), grid
        )
        print(f'{best_hyperparams_quant=}, refitting classifier')
        point_quantifier = cp(point_quantifier).set_params(**best_hyperparams_quant)

        t_init = time()
        training, test_generator = dataset.get_train_testprot_for_eval()
        point_quantifier.fit(*training.Xy)
        tr_time = time() - t_init

        # test
        train_prevalence = training.prevalence()
        results = defaultdict(list)
        pbar = tqdm(enumerate(test_generator()), total=test_generator.total())
        for i, (sample_X, true_prevalence) in pbar:
            t_init = time()
            point_estimate = point_quantifier.predict(sample_X)
            ttime = time() - t_init

            results['true-prevs'].append(true_prevalence)
            results['point-estim'].append(point_estimate)
            results['shift'].append(qp.error.ae(true_prevalence, train_prevalence))
            results['ae'].append(qp.error.ae(prevs_true=true_prevalence, prevs_hat=point_estimate))
            results['rae'].append(qp.error.rae(prevs_true=true_prevalence, prevs_hat=point_estimate))
            results['sre'].append(qp.error.sre(prevs_true=true_prevalence, prevs_hat=point_estimate, prevs_train=train_prevalence))
            results['test-time'].append(ttime)

            pbar.set_description(
                f'{method_name} MAE={np.mean(results["ae"]):.5f} W={np.mean(results["sre"]):.5f}')

        report = {
            'optim_hyper': best_hyperparams_quant,
            'hyper_scores': hyper_scores,
            'train_time': tr_time,
            'train-prev': train_prevalence,
            'results': {k: np.asarray(v) for k, v in results.items()},
        }

        return report


def arg_parse():
    import argparse
    parser = argparse.ArgumentParser()

    parser.add_argument("--method", type=str, default=None, help="Method to run (default: run all methods)")
    parser.add_argument("--modality", type=str, default=None, help="Data modality to use (default: run all modalities)")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset to use (default: run all datasets)")

    args = parser.parse_args()

    filter_method = args.method or None
    filter_modality = args.modality or None
    filter_dataset = args.dataset or None

    return filter_method, filter_modality, filter_dataset


if __name__ == '__main__':

    filter_method, filter_modality, filter_dataset = arg_parse()

    result_dir = Path('./results')

    reports = defaultdict(list)
    datagroups = [UCIMulticlassSmallHandler, UCIMulticlassHandler, VisualDataHandler, CIFAR100Handler, LeQuaHandler, TwitterHandler]
    for datagroup in datagroups:
        if filter_modality is not None and datagroup.data_modality() != filter_modality: continue
        for dataset in datagroup.iter():
            if filter_dataset is not None and dataset.name != filter_dataset: continue

            qp.environ['SAMPLE_SIZE'] = dataset.sample_size
            for method in get_experimental_methods(data_modality=dataset.data_modality()):
                quant_name = method.surrogate_quantifier_name()
                # skip combination?
                if filter_method is not None and quant_name != filter_method: continue
                if method.binary_only() and not dataset.is_binary():
                    continue
                

                print(f'dataset={dataset.name} method={quant_name}')

                result_path = experiment_path(result_dir / 'evaluation' / dataset.data_modality(), dataset.name, quant_name)
                hyper_path = experiment_path(result_dir / 'hyperparams' / dataset.data_modality(), dataset.name, quant_name)

                # if os.path.exists(result_path):
                report = qp.util.pickled_resource(
                    result_path, experiment, dataset, method.surrogate_quantifier(), quant_name, method.hyper_parameters, hyper_path
                )

                print(f'dataset={dataset.name}, '
                      f'method={quant_name}: '
                      f'mae={report["results"]["ae"].mean():.5f}, '
                      f'W={report["results"]["sre"].mean():.5f}'
                      )
    # pv = pd.DataFrame(reports).pivot_table(values=['MAE', 'SRE', 'h'], index='dataset', columns='method', margins=True)
    # print(pv)



