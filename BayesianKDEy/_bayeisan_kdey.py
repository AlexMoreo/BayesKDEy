from sklearn.base import BaseEstimator
import numpy as np

from BayesianKDEy.commons import ILRtransformation
from quapy.method._kdey import KDEBase
from quapy.method.confidence import WithConfidenceABC, ConfidenceRegionABC
from quapy.method.aggregative import AggregativeSoftQuantifier
from collections.abc import Iterable
from numbers import Number

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS


class BayesianKDEy(AggregativeSoftQuantifier, KDEBase, WithConfidenceABC):
    """
    `Bayesian version of KDEy.

    :param classifier: a scikit-learn's BaseEstimator, or None, in which case the classifier is taken to be
        the one indicated in `qp.environ['DEFAULT_CLS']`
    :param val_split:  specifies the data used for generating classifier predictions. This specification
        can be made as float in (0, 1) indicating the proportion of stratified held-out validation set to
        be extracted from the training set; or as an integer (default 5), indicating that the predictions
        are to be generated in a `k`-fold cross-validation manner (with this integer indicating the value
        for `k`); or as a tuple `(X,y)` defining the specific set of data to use for validation. Set to
        None when the method does not require any validation data, in order to avoid that some portion of
        the training data be wasted.
    :param num_warmup: number of warmup iterations for the MCMC sampler (default 500)
    :param num_samples: number of samples to draw from the posterior (default 1000)
    :param mcmc_seed: random seed for the MCMC sampler (default 0)
    :param confidence_level: float in [0,1] to construct a confidence region around the point estimate (default 0.95)
    :param region: string, set to `intervals` for constructing confidence intervals (default), or to
        `ellipse` for constructing an ellipse in the probability simplex, or to `ellipse-clr` for
        constructing an ellipse in the Centered-Log Ratio (CLR) unconstrained space.
    :param prior: an array-like with the alpha parameters of a Dirichlet prior, a scalar real value
        to be broadcast to all classes, or the string 'uniform' for a uniform, uninformative prior (default)
    :param verbose: bool, whether to display progress bar
    """
    def __init__(self,
                 classifier: BaseEstimator=None,
                 fit_classifier=True,
                 val_split: int = 5,
                 kernel='gaussian',
                 bandwidth=0.1,
                 shrinkage=0.0,
                 num_warmup: int = 500,
                 num_samples: int = 1_000,
                 mcmc_seed: int = 0,
                 confidence_level: float = 0.95,
                 region: str = 'intervals',
                 temperature=1.,
                 prior='uniform',
                 verbose: bool = False, 
                 **kwargs):

        if num_warmup <= 0:
            raise ValueError(f'parameter {num_warmup=} must be a positive integer')
        if num_samples <= 0:
            raise ValueError(f'parameter {num_samples=} must be a positive integer')
        assert ((isinstance(prior, str) and prior == 'uniform') or
                isinstance(prior, Number) or
                (isinstance(prior, Iterable) and all(isinstance(v, Number) for v in prior))), \
            f'wrong type for {prior=}; expected "uniform", a real scalar, or an array-like of real values'
        # assert temperature>0., f'temperature must be >0'
        assert 0 <= shrinkage < 1, 'shrinkage must be in [0,1)'
        assert shrinkage == 0 or kernel != 'gaussian', (
            f'wrong combination of {shrinkage=}>0 and {kernel=}; '
            'shrinkage is only supported for Aitchison/ILR kernels'
        )

        super().__init__(classifier, fit_classifier, val_split)
        assert all(k.startswith('classifier__') for k in kwargs.keys()), 'unexpected kwargs; must start with "classifier__"'
        self.classifier.set_params(**{k.replace('classifier__', ''):v for k,v in kwargs.items()})  # <- improve

        self.bandwidth = KDEBase._check_bandwidth(bandwidth, kernel)
        self.shrinkage = shrinkage
        self.kernel = self._check_kernel(kernel)
        self.num_warmup = num_warmup
        self.num_samples = num_samples
        self.mcmc_seed = mcmc_seed
        self.confidence_level = confidence_level
        self.region = region
        self.temperature = temperature
        self.prior = prior
        self.verbose = verbose

    def aggregation_fit(self, classif_predictions, labels):
        self.mix_densities = self.get_mixture_components(classif_predictions, labels, self.classes_, self.bandwidth, self.kernel)
        #print('num mix ', len(self.mix_densities))
        return self

    def aggregate(self, classif_predictions: np.ndarray):
        self.prevalence_samples = self._bayesian_numpyro(classif_predictions)
        return self.prevalence_samples.mean(axis=0)

    def predict_conf(self, instances, confidence_level=None) -> (np.ndarray, ConfidenceRegionABC):
        if confidence_level is None:
            confidence_level = self.confidence_level
        classif_predictions = self.classify(instances)
        point_estimate = self.aggregate(classif_predictions)
        samples = self.prevalence_samples  # available after calling "aggregate" function
        region = WithConfidenceABC.construct_region(samples, confidence_level=confidence_level, method=self.region)
        return point_estimate, region

    def _bayesian_numpyro(self, X_probs):
        kdes = self.mix_densities
        test_log_densities = np.asarray(
            [self.pdf(kde_i, X_probs, self.kernel, log_densities=True) for kde_i in kdes]
        )

        n_classes = len(kdes)
        if isinstance(self.prior, str) and self.prior == 'uniform':
            alpha = np.ones(n_classes, dtype=float)
        elif isinstance(self.prior, Number):
            alpha = np.full(n_classes, float(self.prior), dtype=float)
        else:
            alpha = np.asarray(self.prior, dtype=float)
            if alpha.ndim != 1 or len(alpha) != n_classes:
                raise ValueError(
                    f'wrong shape for prior; expected {n_classes} values, found shape {alpha.shape}'
                )

        kernel = NUTS(self._numpyro_model)
        mcmc = MCMC(
            kernel,
            num_warmup=self.num_warmup,
            num_samples=self.num_samples,
            num_chains=1,
            progress_bar=self.verbose,
        )

        rng_key = jax.random.PRNGKey(self.mcmc_seed)
        mcmc.run(rng_key, test_log_densities=test_log_densities, alpha=alpha)

        return np.asarray(mcmc.get_samples()["prev"])

    def _numpyro_model(self, test_log_densities, alpha):
        """
        test_densities: shape (n_classes, n_instances,)
        """
        prev = numpyro.sample("prev", dist.Dirichlet(jnp.asarray(alpha)))

        log_likelihood = jnp.sum(
            logsumexp(jnp.log(prev)[:, None] + test_log_densities, axis=0)
        )
        numpyro.factor(
            "loglik", (1.0 / self.temperature) * log_likelihood
        )

    def __numpyro_model__depr(self, test_log_densities, alpha):
        """
        Deprecated NumPyro model kept for reference.
        test_densities: shape (n_classes, n_instances,)
        """
        n_classes = test_log_densities.shape[0]

        # sample in unconstrained R^(n_classes-1)
        z = numpyro.sample(
            "z",
            dist.Normal(0.0, 1.0).expand([n_classes - 1])
        )

        ilr = ILRtransformation(jax_mode=True)
        prev = ilr.inverse(z)  # simplex, shape (n_classes,)

        # for numerical stability:
        # eps = 1e-10
        # prev_safe = jnp.clip(prev, eps, 1.0)
        # prev_safe = prev_safe / jnp.sum(prev_safe)
        # prev = prev_safe

        # from jax import debug
        # debug.print("prev = {}", prev)
        # numpyro.factor(
        #     "check_prev",
        #     jnp.where(jnp.all(prev > 0), 0.0, -jnp.inf)
        # )

        # prior
        if alpha is not None:
            alpha = jnp.asarray(alpha)
            numpyro.factor(
                'log_prior', dist.Dirichlet(alpha).log_prob(prev)
            )
        # if alpha is None, then this corresponds to a weak logistic-normal prior

        # likelihood
        # test_densities = jnp.array(test_densities)
        # likelihoods = jnp.dot(prev, test_densities)
        # likelihoods = jnp.clip(likelihoods, 1e-12, jnp.inf) # numerical stability
        # numpyro.factor(
        #     "loglik", (1.0 / self.temperature) * jnp.sum(jnp.log(likelihoods))
        # )

        log_likelihood = jnp.sum(
            logsumexp(jnp.log(prev)[:, None] + test_log_densities, axis=0)
        )
        numpyro.factor(
            "loglik", (1.0 / self.temperature) * log_likelihood
        )

