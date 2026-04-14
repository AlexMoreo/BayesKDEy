#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"


METHODS=(BoCC BoPCC BaACCT1 BaEMQT1 BaKDEgauT1new BaKDEaitShrink2T1)

#violinplots (errors under different priors)
#MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl python diagnosis/plot_prior_setup_violins.py "${METHODS[@]}" --metric ae --aggregation trial --yscale log --ymin 0.0001 --ymax 0.5 --n-panels 2 --filename violin_ae.pdf --width 9 --height 2
#MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl python diagnosis/plot_prior_setup_violins.py "${METHODS[@]}" --metric sre --aggregation trial --yscale log --ymin 0.000001 --ymax 100 --n-panels 2 --filename violin_sre.pdf --width 9 --height 2
#MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl python diagnosis/plot_prior_setup_violins.py "${METHODS[@]}" --metric l1 --aggregation trial  --ymin 0 --ymax 0.2 --n-panels 2 --filename violin_l1.pdf --width 9 --height 2


#barplots (error by shift)
YLIMS=(--height 2 --ymax 7)
#MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl python diagnosis/plot_rank_by_shift_bars.py all "${METHODS[@]}" --results-dir results --modality text --legend-mode none --reserve-legend-space --show-errors "${YLIMS[@]}" --filename rankbars_text.pdf
#MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl python diagnosis/plot_rank_by_shift_bars.py all "${METHODS[@]}" --results-dir results --modality tabular --legend-mode none --reserve-legend-space --show-errors "${YLIMS[@]}" --filename rankbars_tabular.pdf
#MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl python diagnosis/plot_rank_by_shift_bars.py all "${METHODS[@]}" --results-dir results --modality image --legend-mode outside --show-errors "${YLIMS[@]}" --filename rankbars_image_with_legend.pdf


# raw LaTeX tables
PYTHONPATH=.:..:../quapy python generate_results.py


# post-processed appendix tables
python diagnosis/postprocess_latex_tables.py \
  results/tables/point/tables/ae.tex \
  results/tables/point/tables/sre.tex \
  --output results/tables/point/tables/ae_sre.tex

python diagnosis/postprocess_latex_tables.py \
  results/tables/point-clr/tables/ae.tex \
  results/tables/point-clr/tables/sre.tex \
  --output results/tables/point-clr/tables/ae_sre.tex

python diagnosis/postprocess_latex_tables.py \
  results/tables/bayesianT1/tables/ae.tex \
  results/tables/bayesianT1/tables/sre.tex \
  --output results/tables/bayesianT1/tables/ae_sre.tex

python diagnosis/postprocess_latex_tables.py \
  results/tables/bayesianTcal/tables/ae.tex \
  results/tables/bayesianTcal/tables/sre.tex \
  --output results/tables/bayesianTcal/tables/ae_sre.tex

python diagnosis/postprocess_latex_tables.py \
  results/tables/bayesianT1/tables/c-CI.tex \
  results/tables/bayesianTcal/tables/c-CI.tex \
  --measure-labels "Temperature=1" "Calibrated Temperature" \
  --shared-prefix-cols 2 \
  --output results/tables/bayesianT1/tables/c-CI_temperature.tex

python diagnosis/postprocess_latex_tables.py \
  results/tables/bayesianT1/tables/cs-CI.tex \
  results/tables/bayesianTcal/tables/cs-CI.tex \
  --measure-labels "Temperature=1" "Calibrated Temperature" \
  --shared-prefix-cols 2 \
  --output results/tables/bayesianT1/tables/cs-CI_temperature.tex

python diagnosis/postprocess_latex_tables.py \
  results/tables/bayesianT1/tables/a-CI.tex \
  results/tables/bayesianTcal/tables/a-CI.tex \
  --measure-labels "Temperature=1" "Calibrated Temperature" \
  --shared-prefix-cols 2 \
  --output results/tables/bayesianT1/tables/a-CI_temperature.tex
