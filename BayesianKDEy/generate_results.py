import pickle
from collections import defaultdict
import re
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import Parallel, delayed
from tqdm import tqdm
import pandas as pd
from glob import glob
from pathlib import Path
import quapy as qp
from scipy.stats import friedmanchisquare, rankdata, studentized_range, wilcoxon
# from BayesianKDEy.commons import RESULT_DIR, experiment_path
from BayesianKDEy.datasets import LeQuaHandler, TwitterHandler, UCIMulticlassHandler, VisualDataHandler, CIFAR100Handler
from quapy.error import dist_aitchison
from quapy.method.confidence import ConfidenceIntervals, ConfidenceIntervalsILR, ConfidenceIntervalsCLR
from quapy.method.confidence import ConfidenceEllipseSimplex, ConfidenceEllipseCLR, ConfidenceEllipseILR, ConfidenceIntervals, ConfidenceRegionABC
import quapy.functional as F
from result_table.src.table import LatexTable
from result_table.src.comparison_group import SelectGreaterThan, SelectByName, SelectSmallerThan
from result_table.src.format import FormatModifierSelectColor
import numpy as np
import pandas as pd
from itertools import chain

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 2000)
pd.set_option('display.max_rows', None)
pd.set_option("display.expand_frame_repr", False)
pd.set_option("display.precision", 4)
pd.set_option("display.float_format", "{:.4f}".format)





#def region_score(true_prev, region: ConfidenceRegionABC):
#    amp = region.montecarlo_proportion(50_000)
#    if true_prev in region:
#        cost = 0
#    else:
#        scale_cost = 1/region.alpha
#        cost = scale_cost * dist_aitchison(true_prev, region.closest_point_in_region(true_prev))
#    return amp + cost


"""
def compute_coverage_amplitude(region_constructor, **kwargs):
    all_samples = results['samples']
    all_true_prevs = results['true-prevs']

    def process_one(samples, true_prevs):
        region = region_constructor(samples, **kwargs)
        if isinstance(region, ConfidenceIntervals) or isinstance(region, ConfidenceIntervalsCLR) or isinstance(region, ConfidenceIntervalsILR):
            winkler = region.mean_winkler_score(true_prevs)
            # winkler_e = region.mean_winkler_score(true_prevs, add_ae=True)
            cov_soft = region.coverage_soft(true_prevs)
        else:
            winkler = None
            # winkler_e = None
            cov_soft = None
        return region.coverage(true_prevs), region.montecarlo_proportion(), winkler, cov_soft

    out = Parallel(n_jobs=3)(
        delayed(process_one)(samples, true_prevs)
        for samples, true_prevs in tqdm(
            zip(all_samples, all_true_prevs),
            total=len(all_samples),
            desc='constructing ellipses'
        )
    )

    # unzip results
    coverage, amplitude, winkler, cov_soft = zip(*out)
    return list(coverage), list(amplitude), list(winkler), list(cov_soft)


def update_pickle(report, pickle_path, updated_dict:dict):
    for k,v in updated_dict.items():
        report[k]=v
    pickle.dump(report, open(pickle_path, 'wb'), protocol=pickle.HIGHEST_PROTOCOL)


def update_pickle_with_region(report, file, conf_name, conf_region_class, **kwargs):
    if f'coverage-{conf_name}' not in report:
        covs, amps, winkler, cov_soft = compute_coverage_amplitude(conf_region_class, **kwargs)

        update_fields = {
            f'coverage-{conf_name}': covs,
            f'amplitude-{conf_name}': amps,
            f'winkler-{conf_name}': winkler,
            f'coverage-soft-{conf_name}': cov_soft
        }

        update_pickle(report, file, update_fields)
"""

"""
def pareto_front(df, x_col, y_col, maximize_y=True, minimize_x=True):    
    #Returns a boolean mask indicating whether each row is Pareto-optimal.
    
    X = df[x_col].values
    Y = df[y_col].values

    is_pareto = np.ones(len(df), dtype=bool)

    for i in range(len(df)):
        if not is_pareto[i]:
            continue
        for j in range(len(df)):
            if i == j:
                continue

            better_or_equal_x = X[j] <= X[i] if minimize_x else X[j] >= X[i]
            better_or_equal_y = Y[j] >= Y[i] if maximize_y else Y[j] <= Y[i]

            strictly_better = (
                (X[j] < X[i] if minimize_x else X[j] > X[i]) or
                (Y[j] > Y[i] if maximize_y else Y[j] < Y[i])
            )

            if better_or_equal_x and better_or_equal_y and strictly_better:
                is_pareto[i] = False
                break

    return is_pareto

def plot_coverage_vs_amplitude(
    df,
    coverage_col,
    amplitude_col="a-CI",
    method_col="method",
    dataset_col=None,
    error_col=None,
    error_threshold=None,
    nominal_coverage=0.95,
    title=None,
):
    df_plot = df.copy()

    # Optional error filtering
    if error_col is not None and error_threshold is not None:
        df_plot = df_plot[df_plot[error_col] <= error_threshold]

    # Compute Pareto front
    pareto_mask = pareto_front(
        df_plot,
        x_col=amplitude_col,
        y_col=coverage_col,
        maximize_y=True,
        minimize_x=True
    )

    plt.figure(figsize=(7, 6))

    # Base scatter
    sns.scatterplot(
        data=df_plot,
        x=amplitude_col,
        y=coverage_col,
        hue=method_col,
        # style=dataset_col,
        alpha=0.6,
        s=60,
        legend=True
    )

    # Highlight Pareto front
    plt.scatter(
        df_plot.loc[pareto_mask, amplitude_col],
        df_plot.loc[pareto_mask, coverage_col],
        facecolors='none',
        edgecolors='black',
        s=120,
        linewidths=1.5,
        label="Pareto front"
    )

    # Nominal coverage line
    plt.axhline(
        nominal_coverage,
        linestyle="--",
        color="gray",
        linewidth=1,
        label="Nominal coverage"
    )

    plt.xlabel("Amplitude (fraction of simplex)")
    plt.ylabel("Coverage")
    plt.ylim(0, 1.05)

    if title is not None:
        plt.title(title)

    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.show()
"""

def nicer_method(name:str):
    replacements = {        
        'BoCC': 'Boots-CC',
        'BoPCC': 'Boots-PCC',
        'BaACC': 'Bayes-ACC',
        'BaEMQ': 'Bayes-EMQ (MAPLS)',
        'ACC': 'BBSE/ACC',
        'EMQ': 'MLLS/EMQ',
        'BaKDEaitShrink2': r'Bayes-KDEy(Ait-$\lambda$)',
        #'BaKDEaitShrink': r'BaKDEy(Ait-$\lambda$)-w',
        'BaKDEait': r'Bayes-KDEy(Ait)',
        'BaKDEgau': r'Bayes-KDEy(Gau)',
        'Tl': r'TL',
        'T1': r'',
        'Tw': r'$^{cal}$',
        'KDEyML': r'KDEy(Gau)',
        'KDEyCLRShrink2': r'KDEy(Ait-$\lambda$)',
        'KDEyCLR': r'KDEy(Ait)',
        'KDEyAitS0.00': r'KDEy(Ait-$\lambda=0.00$)',
        'KDEyAitS0.01': r'KDEy(Ait-$\lambda=0.01$)',
        'KDEyAitS0.25': r'KDEy(Ait-$\lambda=0.25$)',
        'KDEyAitS0.50': r'KDEy(Ait-$\lambda=0.50$)',
        'KDEyAitS0.75': r'KDEy(Ait-$\lambda=0.75$)',
        'KDEyAitS0.90': r'KDEy(Ait-$\lambda=0.90$)',
        'KDEyAitS0.99': r'KDEy(Ait-$\lambda=0.99$)',        
        'new':''
    }
    pattern = re.compile("|".join(re.escape(key) for key in sorted(replacements, key=len, reverse=True)))
    return pattern.sub(lambda match: replacements[match.group(0)], name)


def nicer_data(name:str):
    replacements = {
        'cifar': 'CIFAR',
        '-l': '',
        'mnist': 'MNIST',
        'fashionmnist': 'fashionMNIST',
        'svhn': 'SVHN',
    }
    for k, v in replacements.items():
        name = name.replace(k, v)
    return name


DATASET_HANDLERS = [UCIMulticlassHandler, TwitterHandler, LeQuaHandler, CIFAR100Handler, VisualDataHandler]   

data_modalities = {}
#for handler in DATASET_HANDLERS:
#    for handler.

def macro_dataset_table(df: pd.DataFrame, value: str, method: str = 'method', benchmark: str = 'dataset'):
    """
    Builds a dataset x method table by averaging repeated samples within each dataset-method pair.

    This is the right representation for macro-level statistical tests across datasets.
    """
    grouped = (
        df.groupby([benchmark, method], as_index=False)[value]
        .mean()
    )
    return grouped.pivot(index=benchmark, columns=method, values=value)


def average_ranks_table(df: pd.DataFrame, value: str, method: str = 'method', benchmark: str = 'dataset',
                        lower_is_better: bool = True) -> pd.Series:
    """
    Returns average per-dataset ranks for each method using the macro-level dataset table.
    """
    pv = macro_dataset_table(df, value=value, method=method, benchmark=benchmark)
    score_matrix = pv.to_numpy(dtype=float)
    if lower_is_better:
        ranks = np.vstack([rankdata(row, method='average') for row in score_matrix])
    else:
        ranks = np.vstack([rankdata(-row, method='average') for row in score_matrix])
    return pd.Series(ranks.mean(axis=0), index=pv.columns).sort_values()


def friedman_nemenyi_test(df: pd.DataFrame, value: str, method: str = 'method', benchmark: str = 'dataset',
                          lower_is_better: bool = True, alpha: float = 0.05, target_method: str | None = None):
    """
    Macro-level Friedman omnibus test plus Nemenyi-style post-hoc comparisons.

    Parameters
    ----------
    df:
        Long-form dataframe containing repeated evaluations.
    value:
        Metric column (e.g., 'ae').
    target_method:
        Optional method name. If provided, pairwise post-hoc results versus this method are returned.

    Returns
    -------
    dict with:
      - dataset_table
      - average_ranks
      - friedman_stat
      - friedman_pvalue
      - nemenyi_cd
      - pairwise_vs_target (optional DataFrame)
    """
    pv = macro_dataset_table(df, value=value, method=method, benchmark=benchmark)
    methods = list(pv.columns)
    score_matrix = pv.to_numpy(dtype=float)
    if lower_is_better:
        ranks = np.vstack([rankdata(row, method='average') for row in score_matrix])
    else:
        ranks = np.vstack([rankdata(-row, method='average') for row in score_matrix])
    average_ranks = pd.Series(ranks.mean(axis=0), index=methods).sort_values()

    friedman_stat, friedman_pvalue = friedmanchisquare(*[pv[m].to_numpy() for m in methods])
    n_datasets = len(pv)
    n_methods = len(methods)
    nemenyi_cd = (
        studentized_range.isf(alpha, n_methods, np.inf) / np.sqrt(2)
        * np.sqrt(n_methods * (n_methods + 1) / (6 * n_datasets))
    )

    out = {
        'dataset_table': pv,
        'average_ranks': average_ranks,
        'friedman_stat': friedman_stat,
        'friedman_pvalue': friedman_pvalue,
        'nemenyi_cd': nemenyi_cd,
    }

    if target_method is not None:
        target_rank = float(average_ranks[target_method])
        rows = []
        for competitor in methods:
            if competitor == target_method:
                continue
            diff = abs(float(average_ranks[competitor]) - target_rank)
            q = diff / np.sqrt(n_methods * (n_methods + 1) / (6 * n_datasets))
            pvalue = float(studentized_range.sf(q * np.sqrt(2), n_methods, np.inf))
            rows.append({
                'target_method': target_method,
                'competitor': competitor,
                'rank_diff': diff,
                'nemenyi_pvalue': pvalue,
                'significant': diff > nemenyi_cd,
            })
        out['pairwise_vs_target'] = pd.DataFrame(rows).sort_values(['significant', 'nemenyi_pvalue'], ascending=[False, True])

    return out


def _holm_adjust(pvalues):
    """
    Holm-Bonferroni adjusted p-values.
    """
    pvalues = list(pvalues)
    m = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = [None] * m
    running = 0.0
    for rank, idx in enumerate(order, start=1):
        candidate = (m - rank + 1) * pvalues[idx]
        running = max(running, candidate)
        adjusted[idx] = min(running, 1.0)
    return adjusted


def wilcoxon_holm_test(df: pd.DataFrame, value: str, target_method: str, compare_methods=None,
                       method: str = 'method', benchmark: str = 'dataset', lower_is_better: bool = True,
                       alternative: str = 'two-sided'):
    """
    Macro-level paired Wilcoxon signed-rank tests across datasets, with Holm correction.

    Repeated observations within each dataset/method are averaged first, so the dataset
    remains the unit of replication.
    """
    pv = macro_dataset_table(df, value=value, method=method, benchmark=benchmark)
    if compare_methods is None:
        compare_methods = [m for m in pv.columns if m != target_method]

    rows = []
    raw_pvalues = []
    for competitor in compare_methods:
        target_scores = pv[target_method]
        competitor_scores = pv[competitor]
        diff = target_scores - competitor_scores
        wins = int((diff < 0).sum()) if lower_is_better else int((diff > 0).sum())
        losses = int((diff > 0).sum()) if lower_is_better else int((diff < 0).sum())
        ties = int((diff == 0).sum())
        result = wilcoxon(
            target_scores,
            competitor_scores,
            zero_method='wilcox',
            alternative=alternative,
            method='auto',
        )
        raw_pvalues.append(float(result.pvalue))
        rows.append({
            'target_method': target_method,
            'competitor': competitor,
            'wilcoxon_W': float(result.statistic),
            'pvalue': float(result.pvalue),
            'wins': wins,
            'losses': losses,
            'ties': ties,
            'mean_diff': float(diff.mean()),
            'median_diff': float(diff.median()),
        })

    holm_pvalues = _holm_adjust(raw_pvalues)
    for row, holm_pvalue in zip(rows, holm_pvalues):
        row['holm_pvalue'] = holm_pvalue
        row['significant'] = holm_pvalue < 0.05

    return pd.DataFrame(rows).sort_values(['significant', 'holm_pvalue'], ascending=[False, True])


def pairwise_wilcoxon_holm_matrix(df: pd.DataFrame, value: str, method: str = 'method', benchmark: str = 'dataset',
                                  lower_is_better: bool = True, alternative: str = 'two-sided',
                                  value_col: str = 'holm_pvalue', method_order=None):
    """
    Builds an all-vs-all pairwise Wilcoxon-Holm comparison matrix.

    Each row corresponds to one target method tested against all competitors,
    with Holm correction applied within that target-method family.

    Parameters
    ----------
    value_col:
        Which column from the pairwise Wilcoxon results to pivot into the matrix.
        Typical choices are:
          - 'holm_pvalue'
          - 'pvalue'
          - 'significant'
          - 'mean_diff'
          - 'wins'

    Returns
    -------
    matrix : pd.DataFrame
        Square matrix indexed by target method and competitor.
    long_df : pd.DataFrame
        Long-form pairwise results for all target methods.
    """
    methods = sorted(df[method].unique())
    if method_order is not None:
        provided = [m for m in method_order if m in methods]
        missing = [m for m in methods if m not in provided]
        methods = provided + missing
    all_results = []
    for target_method in methods:
        compare_methods = [m for m in methods if m != target_method]
        pairwise = wilcoxon_holm_test(
            df,
            value=value,
            target_method=target_method,
            compare_methods=compare_methods,
            method=method,
            benchmark=benchmark,
            lower_is_better=lower_is_better,
            alternative=alternative,
        )
        all_results.append(pairwise)

    long_df = pd.concat(all_results, ignore_index=True)
    matrix = long_df.pivot(index='target_method', columns='competitor', values=value_col)
    for m in methods:
        if m not in matrix.index:
            matrix.loc[m] = np.nan
        if m not in matrix.columns:
            matrix[m] = np.nan
    matrix = matrix.reindex(index=methods, columns=methods)
    return matrix, long_df


def pairwise_symbolic_matrix(df: pd.DataFrame, value: str, method: str = 'method', benchmark: str = 'dataset',
                             lower_is_better: bool = True, alternative: str = 'two-sided',
                             equal_symbol: str = '=',
                             nonsignificant_symbol: str = '~',
                             smaller_symbol: str = '<',
                             significant_smaller_symbol: str = '<<',
                             larger_symbol: str = '>',
                             significant_larger_symbol: str = '>>',
                             pvalue_symbol_threshold: float = 0.05,
                             strong_pvalue_symbol_threshold: float = 0.001,
                             method_order=None):
    """
    Builds a symbolic square comparison table from pairwise Wilcoxon-Holm results.

    By default:
      - '=' on the diagonal
      - '~' for non-significant differences
      - '<' / '>' when the Holm-adjusted p-value is < 0.05
      - '<<' / '>>' when the Holm-adjusted p-value is < 0.001
    """
    _, long_df = pairwise_wilcoxon_holm_matrix(
        df,
        value=value,
        method=method,
        benchmark=benchmark,
        lower_is_better=lower_is_better,
        alternative=alternative,
        value_col='holm_pvalue',
        method_order=method_order,
    )

    methods = sorted(df[method].unique())
    if method_order is not None:
        provided = [m for m in method_order if m in methods]
        missing = [m for m in methods if m not in provided]
        methods = provided + missing
    symbol_df = pd.DataFrame(equal_symbol, index=methods, columns=methods, dtype=object)

    for _, row in long_df.iterrows():
        target = row['target_method']
        competitor = row['competitor']
        mean_diff = row['mean_diff']
        holm_pvalue = float(row['holm_pvalue'])

        if mean_diff == 0:
            better = None
        else:
            better = mean_diff < 0 if lower_is_better else mean_diff > 0

        if holm_pvalue < strong_pvalue_symbol_threshold:
            if better is None:
                symbol = nonsignificant_symbol
            elif better:
                symbol = significant_smaller_symbol
            else:
                symbol = significant_larger_symbol
        elif holm_pvalue < pvalue_symbol_threshold:
            if better is None:
                symbol = nonsignificant_symbol
            elif better:
                symbol = smaller_symbol
            else:
                symbol = larger_symbol
        else:
            symbol = nonsignificant_symbol

        symbol_df.loc[target, competitor] = symbol

    return symbol_df, long_df


def print_stat_test_summary(df: pd.DataFrame, value: str, target_method: str, compare_methods=None,
                            family_name: str | None = None, method: str = 'method', benchmark: str = 'dataset',
                            lower_is_better: bool = True):
    """
    Convenience printer for the macro-level tests discussed in the paper.
    """
    family_name = family_name or value
    nemenyi = friedman_nemenyi_test(
        df,
        value=value,
        method=method,
        benchmark=benchmark,
        lower_is_better=lower_is_better,
        target_method=target_method,
    )
    wilc = wilcoxon_holm_test(
        df,
        value=value,
        target_method=target_method,
        compare_methods=compare_methods,
        method=method,
        benchmark=benchmark,
        lower_is_better=lower_is_better,
    )

    print(f'=== {family_name} ===')
    print(f"Friedman chi2={nemenyi['friedman_stat']:.6f}, p={nemenyi['friedman_pvalue']:.6g}")
    print(f"Nemenyi CD={nemenyi['nemenyi_cd']:.6f}")
    print('Average ranks:')
    print(nemenyi['average_ranks'])
    print('\\nWilcoxon-Holm:')
    print(wilc)
    print('\\nNemenyi vs target:')
    print(nemenyi['pairwise_vs_target'])
    print()


def get_datasets_info():
    data_stats = {}
    for handler in DATASET_HANDLERS:
        for dataset in handler.iter():
            train = dataset.get_training()
            data_stats[dataset.name]={
                'n_classes': train.n_classes,
                'tr_size': len(train),
                'tr_prev': F.strprev(train.prevalence()),
                'modality': handler.data_modality()
            }
    return data_stats


def resolve_result_dir(result_dir='./results'):
    result_path = Path(result_dir)
    if result_path.exists():
        return result_path
    alt_path = Path('BayesianKDEy') / result_dir
    if alt_path.exists():
        return alt_path
    return result_path


def load_data_stats(result_dir='./results'):
    tables_dir = resolve_result_dir(result_dir) / 'tables'
    cached_paths = [
        tables_dir / 'dataet_stats.pkl',
        tables_dir / 'dataset_info.pkl',
    ]
    for cached_path in cached_paths:
        if cached_path.exists():
            return pickle.load(open(cached_path, 'rb'))
    return qp.util.pickled_resource(str(cached_paths[0]), get_datasets_info)


def collect_results_dataframe(methods, dataset_class=None, with_uncertainty=True, result_dir='./results', prettify=True, evaluation_name='evaluation'):
    table = defaultdict(list)

    dataset_class = dataset_class or DATASET_HANDLERS

    dataset_order = []
    for handler in dataset_class:
        for dataset in handler.iter():
            dataset_order.append(dataset.name)

    data_stats = load_data_stats(result_dir)

    result_root = resolve_result_dir(result_dir)
    evaluation_dir = f'{result_root}/{evaluation_name}/*/*.pkl'

    for file in tqdm(glob(evaluation_dir), desc='processing results', total=len(glob(evaluation_dir))):
        file = Path(file)
        dataset, method = file.name.replace('.pkl', '').split('__')
        if (method not in methods) or (dataset not in dataset_order):
            continue

        report = pickle.load(open(file, 'rb'))
        results = report['results']
        n_samples = len(results['ae'])

        table['method'].extend([(nicer_method(method) if prettify else method)] * n_samples)
        table['dataset'].extend([(nicer_data(dataset) if prettify else dataset)] * n_samples)
        table['ae'].extend(results['ae'])
        table['rae'].extend(results['rae'])
        table['sre'].extend(results['sre'])
        table['modality'].extend([data_stats[dataset]['modality']] * n_samples)

        if with_uncertainty:
            table['c-CI'].extend(results['coverage-hard'])
            table['cs-CI'].extend(results['coverage-soft'])
            table['a-CI'].extend(results['amplitude'])

    df = pd.DataFrame(table)
    if with_uncertainty and not df.empty:
        df['a-CI'] *= 100
        df['c-CI'] *= 100
        df['cs-CI'] *= 100

    active_datasets = set(table['dataset'])
    if prettify:
        dataset_order = [nicer_data(d) for d in dataset_order if nicer_data(d) in active_datasets]
        method_order = [nicer_method(m) for m in methods if nicer_method(m) in set(table['method'])]
    else:
        dataset_order = [d for d in dataset_order if d in active_datasets]
        method_order = [m for m in methods if m in set(table['method'])]

    return df, dataset_order, method_order, data_stats


def load_selected_hyperparam(result_dir='./results', method_name='KDEyCLRShrink2', param_name='shrinkage', prettify=True):
    result_root = resolve_result_dir(result_dir)
    hyper_files = glob(f'{result_root}/hyperparams/*/*__{method_name}.pkl')
    selected = {}
    for file in hyper_files:
        file = Path(file)
        dataset = file.name.replace(f'__{method_name}.pkl', '')
        best_params, _ = pickle.load(open(file, 'rb'))
        value = best_params.get(param_name, None)
        key = nicer_data(dataset) if prettify else dataset
        selected[key] = value
    return selected


def format_shrinkage_value(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return '---'
    value = float(value)
    if value >= 0.995:
        return '0.999'
    if value <= 0.005:
        return '0.001'
    return f'{value:.3g}'


def add_shrinkage_column_to_latex_table(tex_path, shrinkage_map, column_label=r'$\lambda$'):
    lines = Path(tex_path).read_text().splitlines()
    patched = []
    method_count = None

    for line in lines:
        if line.startswith(r'\begin{tabular}{'):
            match = re.match(r'(\\begin\{tabular\}\{)([^}]+)(\}.*)', line)
            if match and 'c' * (len(match.group(2)) + 1) not in line:
                line = f'{match.group(1)}{match.group(2)}c{match.group(3)}'

        if r'\multicolumn{1}{c}{} &' in line and r'\begin{sideways}' in line:
            method_count = line.count(r'\begin{sideways}')
            if column_label not in line:
                line = re.sub(
                    r'\s*\\\\midrule$',
                    f' & \\begin{{sideways}}{column_label}\\;\\end{{sideways}} \\\\\\midrule',
                    line
                )
            patched.append(line)
            continue

        if '&' in line and r'\begin{sideways}' not in line and not line.startswith(r'\begin{') and not line.startswith(r'\end{'):
            if method_count is None:
                patched.append(line)
                continue

            row_match = re.match(r'^(?P<body>.*?)(?P<ending>\s*\\\\midrule|\s*\\\\)\s*$', line)
            if row_match is None:
                patched.append(line)
                continue

            row_body = row_match.group('body')
            row_ending = row_match.group('ending').strip()
            cells = [cell.strip() for cell in row_body.split('&')]
            row_label = cells[0]
            lookup_label = row_label.replace(r'\_', '_')
            if row_label == 'Rank':
                shrink_text = '---'
            else:
                shrink_text = format_shrinkage_value(shrinkage_map.get(lookup_label))

            expected_without_sidecol = 1 + method_count
            expected_with_sidecol = expected_without_sidecol + 1
            if len(cells) >= expected_with_sidecol:
                cells = cells[:expected_without_sidecol] + [shrink_text]
            else:
                cells.append(shrink_text)

            line = ' & '.join(cells) + f' {row_ending}'

        patched.append(line)

    Path(tex_path).write_text('\n'.join(patched) + '\n')


def replace_zero_amplitudes_in_latex_table(tex_path):
    lines = Path(tex_path).read_text().splitlines()
    patched = []

    pattern = re.compile(r'(?<![\d>])\$0(?:\.(0+))?\$(\\cellcolor\{[^}]+\})?')

    for line in lines:
        if '&' not in line or line.startswith(r'\begin{') or line.startswith(r'\end{'):
            patched.append(line)
            continue
        parts = [part.strip() for part in line.split('&')]
        row_label = parts[0]
        if row_label in {'Mean', 'Rank'}:
            patched.append(line)
            continue
        def replace_match(match):
            decimals = len(match.group(1) or "")
            threshold = "1" if decimals == 0 else "0." + "0" * (decimals - 1) + "1"
            return rf'$<{threshold}$' + (match.group(2) or '')

        line = pattern.sub(replace_match, line)
        patched.append(line)

    Path(tex_path).write_text('\n'.join(patched) + '\n')


def postprocess_point_clr_tables(result_dir='./results', outdir_name='tables/point-clr'):
    shrinkage_map = load_selected_hyperparam(
        result_dir=result_dir,
        method_name='KDEyCLRShrink2',
        param_name='shrinkage',
        prettify=True,
    )
    tables_dir = resolve_result_dir(result_dir) / outdir_name / 'tables'
    for metric in ['ae', 'sre', 'rae']:
        tex_path = tables_dir / f'{metric}.tex'
        if tex_path.exists():
            add_shrinkage_column_to_latex_table(tex_path, shrinkage_map)


def postprocess_uncertainty_tables(result_dir='./results', outdir_name='tables'):
    tables_dir = resolve_result_dir(result_dir) / outdir_name / 'tables'
    amplitude_tex = tables_dir / 'a-CI.tex'
    if amplitude_tex.exists():
        replace_zero_amplitudes_in_latex_table(amplitude_tex)


def generate_tables(methods, dataset_class=None, with_uncertainty=True, result_dir='./results', outdir_name='tables', evaluation_name='evaluation'):
    df, dataset_order, method_order, data_stats = collect_results_dataframe(
        methods=methods,
        dataset_class=dataset_class,
        with_uncertainty=with_uncertainty,
        result_dir=result_dir,
        prettify=True,
        evaluation_name=evaluation_name
    )

    for region in ['CI']: #, 'CLR', 'ILR', 'CI']:
        error_cols = ['ae', 'sre', 'rae']
        uncertainty_cols = [f'a-{region}', f'c-{region}', f'cs-{region}']
        for column in error_cols + (uncertainty_cols if with_uncertainty else []):
            pv = pd.pivot_table(
                df, index='dataset', columns='method', values=column, margins=True
            )
            #pv['n_classes'] = pv.index.map(n_classes).astype('Int64')
            #pv['tr_size'] = pv.index.map(tr_size).astype('Int64')

            stats = pd.DataFrame.from_dict(data_stats, orient='index')
            pv['n_classes'] = pv.index.map(stats['n_classes']).astype('Int64')
            pv['tr_size'] = pv.index.map(stats['tr_size']).astype('Int64')
            #pv['tr_prev'] = pv.index.map(stats['tr_prev'])

            #pv['tr-prev'] = pv.index.map(tr_prev)
            pv = pv.drop(columns=[col for col in pv.columns if col == "All" or col[-1]=='All'])
            print(f'{column=}')
            print(pv)
            print('-'*80)

            latex = LatexTable.from_dataframe(df, method='method', benchmark='dataset', value=column, name=column)
            latex.format.configuration.show_std = False
            latex.reorder_methods(method_order)
            latex.reorder_benchmarks([nicer_data(d) for d in dataset_order])
            latex.format.configuration.side_columns = True
            if column in error_cols:
                latex.format.configuration.lower_is_better = True
                latex.format.configuration.stat_test = 'wilcoxon'
                #latex.format.configuration.show_std = True
                latex.format.configuration.stat_alpha = 0.05     
                latex.format.configuration.stat_mark = 'dag'
                latex.format.configuration.mean_prec = 4
                latex.format.configuration.with_mean = False

            if column in [f'c-{region}', f'cs-{region}']:
                latex.format.configuration.lower_is_better = False
                latex.format.configuration.stat_test = None
                latex.format.configuration.with_color = False
                latex.format.configuration.best_in_bold = False
                latex.format.configuration.with_rank = False
                latex.format.configuration.with_mean = True
                latex.format.configuration.mean_prec = 0
                latex.add_format_modifier(
                    format_modifier=FormatModifierSelectColor(
                        comparison=SelectGreaterThan(reference_selector=89, input_selector=SelectByName())
                    )
                )
            if column in [f'a-{region}']:
                latex.format.configuration.lower_is_better = True
                latex.format.configuration.stat_test = None
                latex.format.configuration.with_color = False
                latex.format.configuration.best_in_bold = False
                latex.format.configuration.mean_prec = 1
                latex.format.configuration.with_rank = False
                latex.format.configuration.with_mean = True
                latex.add_format_modifier(
                    format_modifier=FormatModifierSelectColor(
                        comparison=SelectSmallerThan(reference_selector=5.1, input_selector=SelectByName())
                    )
                )

            latex.format.configuration.resizebox=.7
            latex.latexPDF(pdf_path=f'{result_dir}/{outdir_name}/{latex.name}.pdf')

    symb, long_df = pairwise_symbolic_matrix(
        df,
        value='ae',
        pvalue_symbol_threshold=0.05,
        strong_pvalue_symbol_threshold=0.001,
        method_order=method_order
    )
    print(symb)
    #print(long_df)

    if outdir_name == 'tables/point-clr':
        postprocess_point_clr_tables(result_dir=result_dir, outdir_name=outdir_name)
    if with_uncertainty:
        postprocess_uncertainty_tables(result_dir=result_dir, outdir_name=outdir_name)


# df = df[df['method']!='BaACC']
# df = df[df['method']!='BaACC*']
# df = df[df['method']!='BaACC+']
# df = df[df['method']!='BaKDE-Ait*']
# df = df[df['method']!='BaKDE-Gau*']
# df = df[df['method']!='BayEMQ*']
# grouped = df.groupby(["method", "dataset"])
# agg = grouped.agg(
#     ae_mean=("ae", "mean"),
#     ae_std=("ae", "std"),
#     sre_mean=("SRE", "mean"),
#     sre_std=("SRE", "std"),
#     coverage_mean=("c-CI", "mean"),
#     coverage_std=("c-CI", "std"),
#     coverage_soft_mean=("cs-CI", "mean"),
#     amplitude_mean=("a-CI", "mean"),
#     amplitude_std=("a-CI", "std"),
# ).reset_index()

#plot_coverage_vs_amplitude(
#    agg,
#    coverage_col="coverage_soft_mean",
#    amplitude_col="amplitude_mean",
#    method_col="method",
#    dataset_col="dataset",
#    nominal_coverage=0.95,
#    title="Marginal coverage vs amplitude"
#)


def generate_point_modality_summary_table(
    methods,
    dataset_class=None,
    result_dir='./results',
    outdir_name='tables/point',
    filename='main_summary.tex',
    caption=(
        r'Point-estimator summary by modality. '
        r'Each entry reports average per-dataset ranks, grouped by modality and overall.'
    ),
    label='tab:main-point',
    ae_decimals=1,
    w_decimals=1,
    evaluation_name='evaluation'
):
    df, _, method_order, _ = collect_results_dataframe(
        methods=methods,
        dataset_class=dataset_class,
        with_uncertainty=False,
        result_dir=result_dir,
        prettify=False,
        evaluation_name=evaluation_name
    )

    if df.empty:
        raise ValueError('No point-estimation results found for the requested methods.')

    per_dataset = (
        df.groupby(['dataset', 'modality', 'method'], as_index=False)[['ae', 'sre']]
        .mean()
    )
    modalities = ['tabular', 'text', 'image']

    def average_rank_by_group(data: pd.DataFrame, metric: str) -> pd.Series:
        if data.empty:
            return pd.Series(dtype=float)
        pv = data.pivot(index='dataset', columns='method', values=metric)
        pv = pv.reindex(columns=[m for m in method_order if m in pv.columns])
        score_matrix = pv.to_numpy(dtype=float)
        ranks = np.vstack([rankdata(row, method='average') for row in score_matrix])
        return pd.Series(ranks.mean(axis=0), index=pv.columns)

    rank_tables = {}
    for metric in ['ae', 'sre']:
        for modality in modalities:
            subset = per_dataset[per_dataset['modality'] == modality]
            rank_tables[f'{metric}_{modality}'] = average_rank_by_group(subset, metric)
        rank_tables[f'{metric}_avg'] = average_rank_by_group(per_dataset, metric)

    summary_rows = []
    for method in method_order:
        row = {'label': nicer_method(method)}
        present = False
        for metric in ['ae', 'sre']:
            for modality in modalities + ['avg']:
                series = rank_tables[f'{metric}_{modality}']
                value = float(series[method]) if method in series.index else np.nan
                row[f'{metric}_{modality}'] = value
                present = present or not np.isnan(value)
        if present:
            summary_rows.append(row)

    def latex_pad_number(value: float, decimals: int = 1) -> str:
        rendered = f'{value:.{decimals}f}'
        integer_part = rendered.split('.')[0].lstrip('-')
        if len(integer_part) == 1:
            return rf'\phantom{{0}}{rendered}'
        return rendered

    def fmt_value(value: float, decimals: int, bold: bool = False) -> str:
        rendered = latex_pad_number(value, decimals=decimals)
        return rf'\textbf{{{rendered}}}' if bold else rendered

    best = {}
    for metric in ['ae', 'sre']:
        for modality in modalities + ['avg']:
            key = f'{metric}_{modality}'
            values = [row[key] for row in summary_rows if not np.isnan(row[key])]
            best[key] = min(values) if values else np.nan

    lines = [
        r'\begin{table*}[t]',
        r'\centering',
        rf'\caption{{{caption}}}',
        rf'\label{{{label}}}',
        r'\begin{tabular}{lcccc cccc}',
        r'\toprule',
        r'& \multicolumn{4}{c}{AE rank} & \multicolumn{4}{c}{\(W\) rank} \\',
        r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',
        r'Method & tabular & text & image & avg & tabular & text & image & avg \\',
        r'\midrule',
    ]

    for row in summary_rows:
        ae_cells = []
        for modality in modalities + ['avg']:
            key = f'ae_{modality}'
            ae_cells.append(fmt_value(row[key], ae_decimals, bold=np.isclose(row[key], best[key])))
        w_cells = []
        for modality in modalities + ['avg']:
            key = f'sre_{modality}'
            w_cells.append(fmt_value(row[key], w_decimals, bold=np.isclose(row[key], best[key])))
        lines.append(f"{row['label']} & " + ' & '.join(ae_cells + w_cells) + r' \\')

    lines.extend([
        r'\bottomrule',
        r'\end{tabular}',
        r'\end{table*}',
    ])

    out_path = resolve_result_dir(result_dir) / outdir_name / 'tables' / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(lines) + '\n')
    print(f'saved point summary table to {out_path}')


def summary_method_label(method_name: str) -> str:
    labels = {
        'BoCC': 'Bootstrap-CC',
        'BoPCC': 'Bootstrap-PCC',
        'BaACC': 'Bayesian ACC',
        'BaACCT1': 'Bayesian ACC',
        'BaACCTw': 'Bayesian ACC',
        'BaEMQ': 'Bayesian EMQ',
        'BaEMQT1': 'Bayesian EMQ',
        'BaEMQTw': 'Bayesian EMQ',
        'BaKDEgau': 'Bayesian KDE (Gaussian)',
        'BaKDEgauT1': 'Bayesian KDE (Gaussian)',
        'BaKDEgauT1new': 'Bayesian KDE (Gaussian)',
        'BaKDEgauTw': 'Bayesian KDE (Gaussian)',
        'BaKDEait': r'Bayesian KDE (Ait-$\lambda$)',
        'BaKDEaitT1': r'Bayesian KDE (Ait-$\lambda$)',
        'BaKDEaitT1new': r'Bayesian KDE (Ait-$\lambda$)',
        'BaKDEaitTw': r'Bayesian KDE (Ait-$\lambda$)',
        'BaKDEaitShrinkT1': r'Bayesian KDE (Ait-$\lambda$)',
        'BaKDEaitShrinkTw': r'Bayesian KDE (Ait-$\lambda$)',
        'BaKDEaitShrink2T1': r'Bayesian KDE (Ait-$\lambda$)',
        'BaKDEaitShrink2Tw': r'Bayesian KDE (Ait-$\lambda$)',
    }
    return labels.get(method_name, nicer_method(method_name))


def collect_bayesian_summary_rows(
    methods,
    dataset_class=None,
    result_dir='./results',
    nominal_coverage=95.0,
    include_ranks=True,
    evaluation_name='evaluation'
):
    df, _, method_order, _ = collect_results_dataframe(
        methods=methods,
        dataset_class=dataset_class,
        with_uncertainty=True,
        result_dir=result_dir,
        prettify=False,
        evaluation_name=evaluation_name
    )

    ae_ranks = average_ranks_table(df, value='ae', lower_is_better=True) if include_ranks else None
    sre_ranks = average_ranks_table(df, value='sre', lower_is_better=True) if include_ranks else None
    per_dataset = (
        df.groupby(['dataset', 'method'], as_index=False)[['c-CI', 'cs-CI', 'a-CI']]
        .mean()
    )

    rows = []
    for method in method_order:
        method_df = per_dataset[per_dataset['method'] == method]
        if method_df.empty:
            continue
        hard_cov_gap = np.maximum(0.0, nominal_coverage - method_df['c-CI'].to_numpy(dtype=float))
        soft_cov_gap = np.maximum(0.0, nominal_coverage - method_df['cs-CI'].to_numpy(dtype=float))
        amplitude = method_df['a-CI'].to_numpy(dtype=float)
        row = {
            'method': method,
            'label': summary_method_label(method),
            'hard_cov_gap_mean': float(hard_cov_gap.mean()),
            'hard_cov_gap_std': float(hard_cov_gap.std(ddof=0)),
            'soft_cov_gap_mean': float(soft_cov_gap.mean()),
            'soft_cov_gap_std': float(soft_cov_gap.std(ddof=0)),
            'amplitude_mean': float(amplitude.mean()),
            'amplitude_std': float(amplitude.std(ddof=0)),
        }
        if include_ranks:
            row['ae_rank'] = float(ae_ranks[method])
            row['w_rank'] = float(sre_ranks[method])
        rows.append(row)

    return rows


def generate_main_bayesian_summary_table(
    methods,
    dataset_class=None,
    result_dir='./results',
    outdir_name='tables/bayesianT1',
    filename='main_summary.tex',
    caption=r'Bayesian uncertainty-aware quantification summary at \(T=1\). Lower is better for all columns.',
    label='tab:main-bayes',
    nominal_coverage=95.0,
):
    rows = collect_bayesian_summary_rows(
        methods=methods,
        dataset_class=dataset_class,
        result_dir=result_dir,
        nominal_coverage=nominal_coverage,
        include_ranks=True,
    )

    lines = [
        r'\begin{table*}[t]',
        r'\centering',
        rf'\caption{{{caption}}}',
        rf'\label{{{label}}}',
        r'\begin{tabular}{lccccc}',
        r'\toprule',
        r'Method & AE rank & \(W\) rank & hard-cov gap & soft-cov gap & amplitude \\',
        r'\midrule',
    ]
    for row in rows:
        lines.append(
            f"{row['label']} & {row['ae_rank']:.1f} & {row['w_rank']:.1f} & "
            f"${row['hard_cov_gap_mean']:.0f} \\pm {row['hard_cov_gap_std']:.0f}$ & "
            f"${row['soft_cov_gap_mean']:.0f} \\pm {row['soft_cov_gap_std']:.0f}$ & "
            f"${row['amplitude_mean']:.2f} \\pm {row['amplitude_std']:.2f}$ \\\\"
        )
    lines.extend([
        r'\bottomrule',
        r'\end{tabular}',
        r'\end{table*}',
    ])

    out_path = resolve_result_dir(result_dir) / outdir_name / 'tables' / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(lines) + '\n')
    print(f'saved summary table to {out_path}')


def generate_combined_bayesian_summary_table(
    methods_t1,
    methods_tcal,
    dataset_class=None,
    result_dir='./results',
    outdir_name='tables',
    filename='main_summary_combined.tex',
    caption=(
        r'Bayesian uncertainty-aware quantification summary. '
        r'AE and \(W\) ranks are reported for the \(T=1\) setting only. '
        r'Coverage gaps and amplitudes are shown as mean \(\pm\) standard deviation '
        r'across datasets, both for \(T=1\) and for temperature-calibrated models.'
    ),
    label='tab:main-bayes-combined',
    nominal_coverage=95.0,
):
    def compact_label(label_name: str) -> str:
        return (
            label_name
            .replace('Bootstrap-', 'Boots-')
            .replace('Bayesian ', 'Bayes-')
        )

    def latex_pad_number(value: float, decimals: int = 1) -> str:
        rendered = f'{value:.{decimals}f}'
        integer_part = rendered.split('.')[0].lstrip('-')
        if len(integer_part) == 1:
            return rf'\phantom{{0}}{rendered}'
        return rendered

    def fmt_scalar(value: float, bold: bool = False) -> str:
        rendered = latex_pad_number(value, decimals=1)
        return rf'\textbf{{{rendered}}}' if bold else rendered

    def fmt_pm(mean: float, std: float, bold: bool = False) -> str:
        rendered = f'{latex_pad_number(mean, 1)} $\pm$ {latex_pad_number(std, 1)}'
        return rf'\textbf{{{rendered}}}' if bold else rendered

    rows_t1 = collect_bayesian_summary_rows(
        methods=methods_t1,
        dataset_class=dataset_class,
        result_dir=result_dir,
        nominal_coverage=nominal_coverage,
        include_ranks=True,
    )
    rows_tcal = collect_bayesian_summary_rows(
        methods=methods_tcal,
        dataset_class=dataset_class,
        result_dir=result_dir,
        nominal_coverage=nominal_coverage,
        include_ranks=False,
    )

    for row in rows_t1:
        row['compact_label'] = compact_label(row['label'])
    for row in rows_tcal:
        row['compact_label'] = compact_label(row['label'])

    by_label_t1 = {row['compact_label']: row for row in rows_t1}
    by_label_tcal = {row['compact_label']: row for row in rows_tcal}
    label_order = [row['compact_label'] for row in rows_t1]
    bootstrap_labels = {'Boots-CC', 'Boots-PCC'}

    best_ae = min(row['ae_rank'] for row in rows_t1)
    best_w = min(row['w_rank'] for row in rows_t1)
    best_t1_h = min(row['hard_cov_gap_mean'] for row in rows_t1)
    best_t1_s = min(row['soft_cov_gap_mean'] for row in rows_t1)
    best_t1_a = min(row['amplitude_mean'] for row in rows_t1)
    non_boot_tcal = [row for row in rows_tcal if row['compact_label'] not in bootstrap_labels]
    best_tcal_h = min(row['hard_cov_gap_mean'] for row in non_boot_tcal)
    best_tcal_s = min(row['soft_cov_gap_mean'] for row in non_boot_tcal)
    best_tcal_a = min(row['amplitude_mean'] for row in non_boot_tcal)

    lines = [
        r'\begin{table*}[t]',
        r'\centering',
        rf'\caption{{{caption}}}',
        rf'\label{{{label}}}',
        r'\begin{tabular}{lccccc ccc}',
        r'\toprule',
        r'& & & \multicolumn{3}{c}{Temperature \(=1\)} & \multicolumn{3}{c}{Calibrated} \\',
        r'\cmidrule(lr){4-6}\cmidrule(lr){7-9}',
        r'Method & AE rank & \(W\) rank & h-cov gap & s-cov gap & amp & h-cov gap & s-cov gap & amp \\',
        r'\midrule',
    ]

    for label_name in label_order:
        row_t1 = by_label_t1[label_name]
        row_tcal = by_label_tcal.get(label_name)

        ae_cell = fmt_scalar(row_t1['ae_rank'], bold=np.isclose(row_t1['ae_rank'], best_ae))
        w_cell = fmt_scalar(row_t1['w_rank'], bold=np.isclose(row_t1['w_rank'], best_w))
        t1_h_cell = fmt_pm(row_t1['hard_cov_gap_mean'], row_t1['hard_cov_gap_std'], bold=np.isclose(row_t1['hard_cov_gap_mean'], best_t1_h))
        t1_s_cell = fmt_pm(row_t1['soft_cov_gap_mean'], row_t1['soft_cov_gap_std'], bold=np.isclose(row_t1['soft_cov_gap_mean'], best_t1_s))
        t1_a_cell = fmt_pm(row_t1['amplitude_mean'], row_t1['amplitude_std'], bold=np.isclose(row_t1['amplitude_mean'], best_t1_a))

        if label_name in bootstrap_labels or row_tcal is None:
            tcal_h_cell = '---'
            tcal_s_cell = '---'
            tcal_a_cell = '---'
        else:
            tcal_h_cell = fmt_pm(row_tcal['hard_cov_gap_mean'], row_tcal['hard_cov_gap_std'], bold=np.isclose(row_tcal['hard_cov_gap_mean'], best_tcal_h))
            tcal_s_cell = fmt_pm(row_tcal['soft_cov_gap_mean'], row_tcal['soft_cov_gap_std'], bold=np.isclose(row_tcal['soft_cov_gap_mean'], best_tcal_s))
            tcal_a_cell = fmt_pm(row_tcal['amplitude_mean'], row_tcal['amplitude_std'], bold=np.isclose(row_tcal['amplitude_mean'], best_tcal_a))

        lines.append(
            f"{label_name} & {ae_cell} & {w_cell} & {t1_h_cell} & {t1_s_cell} & {t1_a_cell} & {tcal_h_cell} & {tcal_s_cell} & {tcal_a_cell} \\\\"
        )

    lines.extend([
        r'\bottomrule',
        r'\end{tabular}',
        r'\end{table*}',
    ])

    out_path = resolve_result_dir(result_dir) / outdir_name / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(lines) + '\n')
    print(f'saved combined summary table to {out_path}')


if __name__ == '__main__':

    # notational conventions:
    # posfix=new, only for Bayesian KDE variats, is an improved implementation affecting the prior
    # posfix=Tw, temperature calibration with a Winkler score criterio (with the proper alpha=0.05)
    # posfix=T1, without temperature calibration, i.e., with default T=1
    # bayesian methods with no posfix correspond to temperature calibration with improper alpha = 0.005

    

    #methods = ['BaACCT1', 'BaEMQT1', 'BaKDEgauT1','BaKDEgauT1new', 'BaKDEaitT1','BaKDEaitT1new',]
    #generate_tables(methods=methods, outdir_name='tables/temp_check', with_uncertainty=True)

    #methods = ['BoCC', 'BoPCC', 'BaACC', 'BaEMQ', 'BaKDEgau',  'BaKDEait']
    #generate_tables(methods=methods, outdir_name='tables/bayesian', with_uncertainty=True)

    #methods = ['BaACC', 'BaACCT1','BaACCTw',  'BaEMQ',  'BaEMQT1','BaEMQTw', 'BaKDEgau', 'BaKDEgauT1','BaKDEgauTw', 'BaKDEait', 'BaKDEaitTw','BaKDEaitShrinkT1','BaKDEaitShrinkTw']
    #generate_tables(methods=methods, outdir_name='tables/temp_check', with_uncertainty=True)

    methods = ['CC', 'PCC', 'ACC', 'EMQ', 'KDEyML', 'KDEyCLR', 'KDEyCLRShrink2']     # 'KDEyCLR',
    generate_tables(methods=methods, outdir_name='tables/point-clr', with_uncertainty=False)
    
    methods = ['CC', 'PCC', 'ACC', 'EMQ', 'KDEyML',  'KDEyCLRShrink2']     # 'KDEyCLR',
    generate_tables(methods=methods, outdir_name='tables/point', with_uncertainty=False)
    generate_point_modality_summary_table(methods=methods, outdir_name='tables/point')
    #methods = ['CC', 'PCC', 'ACC', 'EMQ', 'KDEyML', 'KDEyCLR', 'KDEyCLRShrink',  'KDEyCLRShrink2']     
    #generate_tables(methods=methods, outdir_name='tables/point2', with_uncertainty=False)
    
    methods_t1 = ['BoCC', 'BoPCC', 'BaACCT1', 'BaEMQT1', 'BaKDEgauT1new',   'BaKDEaitShrink2T1']  # 'BaKDEaitT1new', 'BaKDEaitShrinkT1', 
    generate_tables(methods=methods_t1, outdir_name='tables/bayesianT1', with_uncertainty=True)
    generate_main_bayesian_summary_table(methods=methods_t1, outdir_name='tables/bayesianT1')

    methods_tcal = ['BoCC', 'BoPCC', 'BaACCTw', 'BaEMQTw', 'BaKDEgauTw',  'BaKDEaitShrink2Tw'] # 'BaKDEaitTw',  'BaKDEaitShrinkTw', 
    generate_tables(methods=methods_tcal, outdir_name='tables/bayesianTcal', with_uncertainty=True)
    generate_main_bayesian_summary_table(methods=methods_tcal, outdir_name='tables/bayesianTcal')
    generate_combined_bayesian_summary_table(methods_t1=methods_t1, methods_tcal=methods_tcal, outdir_name='tables')

    #methods = ['KDEyCLRShrink', 'BaKDEaitShrinkT1', 'BaKDEaitShrinkTw']
    #generate_tables(methods=methods, outdir_name='tables/calibration_check', with_uncertainty=False)

    # shrinkage-lambda inspection
    #methods = [f'KDEyAitS{x:.2f}' for x in [0.99, 0.9, 0.75, 0.5, 0.25, 0.01, 0.00][::-1]] + ['KDEyML' ]
    #generate_tables(methods=methods, dataset_class=[LeQuaHandler], outdir_name='tables/shrinkage', with_uncertainty=False)

    # varying alpha-prior and alpha-test
    #methods_t1 = ['BoCC', 'BoPCC', 'BaACCT1', 'BaEMQT1', 'BaKDEgauT1new',   'BaKDEaitShrink2T1']
    #for prior_alpha, test_alpha in [(0.3, 0.1), (3.0, 10.0)]:
    #    configname = f'alphaprior{prior_alpha}_alphatest{test_alpha}'
    #    evaluation_name = f'evaluation'+configname

    #    generate_tables(methods=methods_t1, outdir_name=f'tables/bayesianT1_{configname}', with_uncertainty=True, evaluation_name=evaluation_name)
        #generate_main_bayesian_summary_table(methods=methods_t1, outdir_name='tables/bayesianT1')


    # LeQua 2022: T1B
    # AE in  [0.01173,0.02799] SLD=0.01976 : we got KDEyML=0.0145(not opmin), EMQ=0.01192(optim)
    # RAE in [0.87987,2.26462] SLD=1.18207 : we got KDEyML=1.33(not opmin)  ,

    # LeQua 2024: T2
    # AE in  [0.01274, 0.02097] KDEy=0.0136, SLD=0.0134 : we got KDEyML=0.025(not opmin), EMQ=0.01367(optim)
    # RAE in [0.92173, 2.67505] KDEy=1.2016, SLD=1.1615 : we got KDEyML=2.39(not opmin)
