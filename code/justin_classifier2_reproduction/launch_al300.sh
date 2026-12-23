#!/bin/sh
# usage: launch_al300.sh PARTITION_INDEX  (formal convergence-adjusted AL; resumable)
cd /home/user/rl_quantum_2026summer/code/justin_classifier2_reproduction
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=/home/user/rl_quantum_2026summer/code/active_learning_studies/pair_disjoint_not_image_disjoint:/home/user/rl_quantum_2026summer/code/active_learning_program
set -- "$1" "202,402,406,410,414,418,422,426" "303,403,407,411,415,419,423,427" "400,404,408,412,416,420,424,428" "401,405,409,413,417,421,425,429"
i=$1; shift; eval seeds=\${$((i+1))}
JR_EPOCHS=300 JU_THREADS=1 JU_RESULTS=relabeled_v18_justin_frozen_al_300ep PAIR_STUDY_SEEDS=$seeds exec python -W ignore justin_al_study.py
