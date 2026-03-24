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
from datasets import LeQuaHandler, UCIMulticlassHandler, DatasetHandler, VisualDataHandler, CIFAR100Handler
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
from map_experiments import experiment, arg_parse
from logit_calibration import TemperatureScalingFromLogits


def point_estimator_methods(data_modality):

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

    kdey_hyper_clr = {'bandwidth': np.logspace(-1, 1, 10), **cls_hyper}    

    for shrinkage in [0.99, 0.9, 0.75, 0.5, 0.25, 0.01, 0.00]:
        yield f'KDEyAitS{shrinkage:.2f}', KDEyML(classifier=cls(), kernel='aitchison', shrinkage=shrinkage), kdey_hyper_clr



if __name__ == '__main__':

    filter_method, filter_modality, filter_dataset = arg_parse()

    result_dir = Path('./results')

    reports = defaultdict(list)
    datagroups = [LeQuaHandler]
    for datagroup in datagroups:
        if filter_modality is not None and datagroup.data_modality() != filter_modality: continue
        for dataset in datagroup.iter():
            if filter_dataset is not None and dataset.name != filter_dataset: continue

            qp.environ['SAMPLE_SIZE'] = dataset.sample_size
            for quant_name, method, hyper_parameters in point_estimator_methods(data_modality=dataset.data_modality()):
                # skip combination?
                if filter_method is not None and quant_name != filter_method: continue

                print(f'dataset={dataset.name} method={quant_name}')

                result_path = experiment_path(result_dir / 'evaluation' / dataset.data_modality(), dataset.name, quant_name)
                hyper_path = experiment_path(result_dir / 'hyperparams' / dataset.data_modality(), dataset.name, quant_name)

                report = qp.util.pickled_resource(
                    result_path, experiment, dataset, method, quant_name, hyper_parameters, hyper_path
                )

                print(f'dataset={dataset.name}, '
                      f'method={quant_name}: '
                      f'mae={report["results"]["ae"].mean():.5f}, '
                      f'W={report["results"]["sre"].mean():.5f}'
                      )



