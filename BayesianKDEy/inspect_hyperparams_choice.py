import os.path

from BayesianKDEy.datasets import UCIMulticlassHandler, LeQuaHandler, VisualDataHandler, CIFAR100Handler
from BayesianKDEy.methods import  BayKDEyAit
from pathlib import Path
import pickle
import numpy as np
from collections import Counter
import matplotlib.pyplot as plt

def plot_bandwidth_scores(score_dict, title=""):
    # dictionary: keys=dataset values=dict{bandwidth: score}
    plt.figure()
    for dataset, band_scores in score_dict.items():
        band_scores = {eval(v)['bandwidth']:k for v, k in band_scores.items()}

        xs = sorted(band_scores.keys())
        ys = [band_scores[x] for x in xs]
        plt.plot(xs, ys, marker="o", label=dataset)

    plt.xscale("log")
    plt.xlabel("Bandwidth")
    plt.ylabel("Performance")
    plt.title(f"Bandwidth vs Performance")
    plt.grid(True)
    plt.show()




# method = BayKDEyAit()

hyper_path = Path('./results/hyperparams/image')
surrogate_quantifier_name = 'KDEyCLR'

band_choices = []
dataset_scores = {}
for dataset_handler in [VisualDataHandler]: #, UCIMulticlassHandler]:
    for dataset in dataset_handler.iter():
        print(dataset.name)
        path = hyper_path / f'{dataset.name}__{surrogate_quantifier_name}.pkl'
        if os.path.exists(path):
            chosen, all_scores = pickle.load(open(path, 'rb'))
            # chosen = pickle.load(open(hyper_path / f'{dataset.name}__{method.surrogate_quantifier_name()}.pkl', 'rb'))
            # for k,v in chosen.items():
            print(f'\tbandwidth\t{chosen["bandwidth"]:4f}')
            # print(f'{dataset.name}\t{chosen["estimator__C"]}\t{chosen["classifier__class_weight"]}\t{chosen["bandwidth"]}')
            band_choices.append(chosen["bandwidth"])
            dataset_scores[dataset.name] = all_scores

    plot_bandwidth_scores(dataset_scores)


# print(f'bandwidth candidates are {[f"{b:4f}" for b in method.quantifier_hyperparameters()["bandwidth"]]}')
counter = Counter(band_choices)
for b, count in counter.items():
    print(f'\t{b:.4f}\t{count}')

print(f'maximum = {max(b for b,count in counter.items() if count>0)}')
print(f'minimum = {min(b for b,count in counter.items() if count>0)}')

v = np.linspace(0.05, 2, 10)
print(v)
# npoints = 11
# v = np.linspace(-1,1,npoints)
# sel = v[3]
# v2 = np.linspace(v[2],v[4],npoints+2)[1:-1]
# print(v)
# print(v2)
# v3 = np.linspace(v[2],v[3],npoints//2+2)[1:-1]
# v4 = np.linspace(v[3],v[4],npoints//2+2)[1:-1]
# print(v3)
# print(v4)
#
