from pathlib import Path
from copy import deepcopy as cp
import quapy as qp
from BayesianKDEy.methods import get_experimental_methods, MethodDescriptor
from commons import experiment_path
from datasets import LeQuaHandler, UCIMulticlassHandler, DatasetHandler, VisualDataHandler, CIFAR100Handler, TwitterHandler
from quapy.method.confidence import ConfidenceIntervals
from temperature_calibration import temp_calibration
from quapy.method.aggregative import AggregativeQuantifier
from quapy.model_selection import GridSearchQ
import numpy as np
from tqdm import tqdm
from collections import defaultdict
from time import time


def model_selection(dataset: DatasetHandler, point_quantifier: AggregativeQuantifier, grid: dict):
    with qp.util.temp_seed(0):
        point_quantifier = cp(point_quantifier)
        print(f'performing model selection for {point_quantifier.__class__.__name__} with grid {grid}')
        # model selection
        if len(grid)>0:
            train, val_prot = dataset.get_train_valprot_for_modsel()
            print(val_prot)
            mod_sel = GridSearchQ(
                model=point_quantifier,
                param_grid=grid,
                protocol=val_prot,
                refit=False,
                n_jobs=qp.environ['N_JOBS'],
                verbose=True
            ).fit(*train.Xy)
            best_params = mod_sel.best_params_
            all_params = mod_sel.param_scores_
        else:
            best_params = {}
            all_params = {}

        return best_params, all_params


def temperature_calibration(dataset: DatasetHandler, uncertainty_quantifier):
    temperature = None
    if hasattr(uncertainty_quantifier, 'temperature'): 
        if uncertainty_quantifier.temperature is None:
            print('calibrating temperature')
            train, val_prot = dataset.get_train_valprot_for_modsel()
            temp_grid=[1., .5, 1.5, 2., 5., 10., 100., 1000.]
            temperature = temp_calibration(uncertainty_quantifier, train, val_prot, temp_grid=temp_grid, n_jobs=-1, amplitude_threshold=1., criterion='winkler', lexicographic=False)
            uncertainty_quantifier.temperature = temperature
        else:
            temperature = uncertainty_quantifier.temperature
    return temperature
    

def experiment(dataset: DatasetHandler, method: MethodDescriptor, hyper_path: Path, alpha_prior: float, alpha_test: float):

    with qp.util.temp_seed(0):
        # model selection
        best_hyperparams_quant, hyper_scores = qp.util.pickled_resource(
            hyper_path, model_selection, dataset, method.surrogate_quantifier(), method.hyper_parameters
        )
        print(f'{best_hyperparams_quant=}')
        point_estimator = method.surrogate_quantifier().set_params(**best_hyperparams_quant)

        t_init = time()
        uncertainty_quantifier = method.uncertainty_aware_quantifier(point_estimator, alpha=alpha_prior)
        temperature = temperature_calibration(dataset, uncertainty_quantifier)
        training, test_generator = dataset.get_train_testprot_for_eval(alpha=alpha_test)
        uncertainty_quantifier.fit(*training.Xy)
        tr_time = time() - t_init

        # test
        train_prevalence = training.prevalence()
        results = defaultdict(list)
        pbar = tqdm(enumerate(test_generator()), total=test_generator.total())
        for i, (sample_X, true_prevalence) in pbar:
            t_init = time()
            point_estimate, conf_inter = uncertainty_quantifier.predict_conf(sample_X)
            ttime = time()-t_init

            conf_inter_Bonferroni_corr = ConfidenceIntervals(
                conf_inter.samples, confidence_level=conf_inter.confidence_level, bonferroni_correction=True
            )

            results['true-prevs'].append(true_prevalence)
            results['point-estim'].append(point_estimate)
            results['shift'].append(qp.error.ae(true_prevalence, train_prevalence))
            results['ae'].append(qp.error.ae(prevs_true=true_prevalence, prevs_hat=point_estimate))
            results['rae'].append(qp.error.rae(prevs_true=true_prevalence, prevs_hat=point_estimate))
            results['sre'].append(qp.error.sre(prevs_true=true_prevalence, prevs_hat=point_estimate, prevs_train=train_prevalence))
            results['coverage-soft'].append(conf_inter.coverage_soft(true_prevalence))
            results['coverage-hard'].append(conf_inter_Bonferroni_corr.coverage(true_prevalence))
            results['amplitude'].append(conf_inter.montecarlo_proportion(n_trials=50_000))
            results['amplitude-bonf'].append(conf_inter_Bonferroni_corr.montecarlo_proportion(n_trials=50_000))
            results['test-time'].append(ttime)
            results['samples'].append(conf_inter.samples)

            pbar.set_description(
                f'{method.name} '
                f'MAE={np.mean(results["ae"]):.5f} '
                f'W={np.mean(results["sre"]):.5f} '
                f'Cov(soft)={np.mean(results["coverage-soft"]):.5f} '
                f'Cov(hard)={np.mean(results["coverage-hard"]):.5f} '
                f'AMP={np.mean(results["amplitude"]):.5f}'
            )

        report = {
            'optim_hyper': best_hyperparams_quant,
            'hyper_scores': hyper_scores,
            'train_time': tr_time,
            'test-time-ave': np.mean(results['test-time']),
            'train-prev': train_prevalence,
            'results': {k:np.asarray(v) for k,v in results.items()},
            'temperature': temperature
        }

        return report



def arg_parse():
    import argparse
    parser = argparse.ArgumentParser()

    parser.add_argument("--method", type=str, default=None, help="Method to run (default: run all methods)")
    parser.add_argument("--modality", type=str, default=None, help="Data modality to use (default: run all modalities)")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset to use (default: run all datasets)")
    parser.add_argument("--handler", type=str, default=None, help="Dataset handler class name to use, e.g. TwitterHandler (default: run all handlers)")
    parser.add_argument("--prior-alpha", type=float, default=1., help="Alpha of prior belief (default: 1, i.e., uniform)")
    parser.add_argument("--test-alpha", type=float, default=1., help="Alpha of test generator (default: 1, i.e., uniform)")

    args = parser.parse_args()

    filter_method = args.method or None
    filter_modality = args.modality or None
    filter_dataset = args.dataset or None
    filter_handler = args.handler or None
    alpha_prior = args.prior_alpha
    alpha_test  = args.test_alpha

    return filter_method, filter_modality, filter_dataset, filter_handler, alpha_prior, alpha_test


if __name__ == '__main__':

    # if requested, only certain method / modality / dataset will be run
    filter_method, filter_modality, filter_dataset, filter_handler, alpha_prior, alpha_test = arg_parse()

    result_dir = Path('./results')

    datagroups = [UCIMulticlassHandler, CIFAR100Handler, VisualDataHandler, LeQuaHandler, TwitterHandler]
    for datagroup in datagroups:
        if filter_handler is not None and datagroup.__name__ != filter_handler: continue
        if filter_modality is not None and datagroup.data_modality() != filter_modality: continue
        for dataset in datagroup.iter():
            if filter_dataset is not None and dataset.name != filter_dataset: continue

            qp.environ['SAMPLE_SIZE'] = dataset.sample_size
            for method in get_experimental_methods(data_modality=dataset.data_modality()):
                # skip combination?
                if filter_method is not None and method.name != filter_method: continue
                if method.binary_only() and not dataset.is_binary():
                    continue

                print(f'dataset={dataset.name} method={method.name}')

                eval_dir = 'evaluation'
                if alpha_prior != 1. or alpha_test != 1.:
                    eval_dir += f'alphaprior{alpha_prior}_alphatest{alpha_test}'
                result_path = experiment_path(result_dir / eval_dir / dataset.data_modality(), dataset.name, method.name)
                hyper_path  = experiment_path(result_dir / 'hyperparams' / dataset.data_modality(), dataset.name, method.surrogate_quantifier_name())

                report = qp.util.pickled_resource(
                    result_path, experiment, dataset, method, hyper_path, alpha_prior, alpha_test
                )

                print(f'dataset={dataset.name}, '
                      f'method={method.name}: '
                      f'mae={report["results"]["ae"].mean():.5f}, '
                      f'W={report["results"]["sre"].mean():.5f}, '
                      f'coverage-soft={report["results"]["coverage-soft"].mean():.5f}, '
                      f'coverage-hard={report["results"]["coverage-hard"].mean():.5f}, '
                      f'amplitude={report["results"]["amplitude"].mean():.5f}, ')




