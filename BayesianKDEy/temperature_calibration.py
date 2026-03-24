from quapy.data import LabelledCollection
from error import mae
from quapy.method.confidence import WithConfidenceABC
from quapy.protocol import AbstractProtocol
import numpy as np
from tqdm import tqdm
import quapy as qp
from joblib import Parallel, delayed
import copy


def temp_calibration(method:WithConfidenceABC,
                     train:LabelledCollection,
                     val_prot:AbstractProtocol,
                     temp_grid=[.5, 1., 1.5, 2., 5., 10., 100.],
                     nominal_coverage=0.95,
                     amplitude_threshold=1.,
                     criterion='winkler',
                     lexicographic=False,
                     mae_tolerance=0.05,
                     n_jobs=1,
                     verbose=True):

    assert (amplitude_threshold == 'auto' or (isinstance(amplitude_threshold, float)) and amplitude_threshold <= 1.), \
        f'wrong value for {amplitude_threshold=}, it must either be "auto" or a float <= 1.0.'
    assert criterion in {'auto', 'winkler'}, f'unknown {criterion=}; valid ones are auto or winkler'

    if amplitude_threshold=='auto':
        n_classes = train.n_classes
        amplitude_threshold = .1/np.log(n_classes+1)

    if isinstance(amplitude_threshold, float) and amplitude_threshold > 0.1:
        print(f'warning: the {amplitude_threshold=} is too large; this may lead to uninformative regions')

    def _evaluate_temperature_job(job_id, temp):

        local_method = copy.deepcopy(method)
        local_method.temperature = temp

        coverage = 0
        amplitudes = []
        winklers = []
        errs = []

        pbar = tqdm(enumerate(val_prot()), position=job_id, total=val_prot.total(), disable=not verbose)

        for i, (sample, prev) in pbar:
            point_estim, conf_region = local_method.predict_conf(sample)

            if prev in conf_region:
                coverage += 1

            amplitudes.append(conf_region.montecarlo_proportion(n_trials=50_000))
            winkler = None
            if criterion=='winkler':
                winkler = conf_region.mean_winkler_score(true_prev=prev, alpha=1-nominal_coverage)
            winklers.append(winkler)
            errs.append(mae(prev, point_estim))

            # errs.append(qp.error.mae(prev, point_estim))
            pbar.set_description(
                f'job={job_id} T={temp}: '
                f'MAE={np.mean(errs):.6f} '
                f'coverage={coverage/(i+1)*100:.2f}% '
                f'amplitude={np.mean(amplitudes)*100:.4f}% '
                f'winkler={np.mean(winklers):.4f}' if criterion=='winkler' else ''
            )

        mean_coverage = coverage / val_prot.total()
        mean_amplitude = np.mean(amplitudes)
        winkler_mean = np.mean(winklers) if criterion=='winkler' else None
        mean_mae = np.mean(errs)

        return temp, mean_coverage, mean_amplitude, winkler_mean, mean_mae

    temp_grid = sorted(temp_grid)
    method.fit(*train.Xy)

    raw_results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_evaluate_temperature_job)(job_id, temp)
        for job_id, temp in tqdm(enumerate(temp_grid), disable=not verbose)
    )
    results = [
        (temp, cov, amp, wink, err)
        for temp, cov, amp, wink, err in raw_results
        if amp < amplitude_threshold
    ]

    chosen_temperature = 1.
    ccov = None
    camp = None
    cwink = None
    cerr = None

    # lexicographic filtering wrt the uncalibrated reference T=1
    feasible_results = results

    if lexicographic and len(results) > 0:
        ref = [r for r in results if np.isclose(r[0], 1.0)]
        if len(ref) == 0:
            raise ValueError(f'{lexicographic=} requires temperature=1.0 to be present in temp_grid')

        ref_temp, ref_cov, ref_amp, ref_wink, ref_err = ref[0]
        mae_limit = ref_err * (1.0 + mae_tolerance)

        feasible_results = [r for r in results if r[4] <= mae_limit]

        if verbose:
            print(
                f'Lexicographic filter: reference T=1.0 has MAE={ref_err:.6f}; '
                f'allowing candidates with MAE <= {mae_limit:.6f} '
                f'({mae_tolerance*100:.1f}% tolerance). '
                f'{len(feasible_results)}/{len(results)} candidates remain.'
            )

    # fallback to T=1 if the filter is too strict
    if len(feasible_results) == 0:
        feasible_results = [ref]

    if len(feasible_results) > 0:
        if criterion=='winkler':
            # choose min winkler
            chosen_temperature, ccov, camp, cwink, cerr = min(feasible_results, key=lambda x: x[3])
        else:
            # choose best coverage (regardless of amplitude), i.e., closest to nominal
            chosen_temperature, ccov, camp, cwink, cerr = min(feasible_results, key=lambda x: abs(x[1]-nominal_coverage))

    if verbose:
        print(
            f'\nChosen_temperature={chosen_temperature:.2f} got '
            f'MAE={cerr:.6f} '
            f'coverage={ccov*100:.2f}% '
            f'amplitude={camp*100:.4f}% '
            + f'winkler={cwink:.4f}' if criterion=='winkler' else ''
        )

    return chosen_temperature






