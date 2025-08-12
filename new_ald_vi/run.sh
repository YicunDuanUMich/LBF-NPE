CUDA_VISIBLE_DEVICES=7 python runner.py -cn spiral method=adaptive exp_name=exp_05-11-1
CUDA_VISIBLE_DEVICES=6 python runner.py -cn spiral method=adaptive exp_name=exp_05-11-2 \
    adaptive_use_stereographic_proj_norm=false \
    coeff_model.output_scale=1.0 \
    suff_model.output_scale=1.0

CUDA_VISIBLE_DEVICES=7 python runner.py -cn object_detection method=adaptive exp_name=exp_05-11-3 \
    adaptive_n_basis_fcns=20
CUDA_VISIBLE_DEVICES=6 python runner.py -cn object_detection method=adaptive exp_name=exp_05-11-4 \
    adaptive_n_basis_fcns=9
CUDA_VISIBLE_DEVICES=5 python runner.py -cn object_detection method=adaptive exp_name=exp_05-11-5 \
    adaptive_n_basis_fcns=36
CUDA_VISIBLE_DEVICES=7 python runner.py -cn object_detection method=adaptive exp_name=exp_05-11-6 \
    adaptive_n_basis_fcns=64

CUDA_VISIBLE_DEVICES=6 python runner.py -cn ring method=adaptive exp_name=exp_05-11-7 \
    adaptive_n_basis_fcns=2

CUDA_VISIBLE_DEVICES=5 python runner.py -cn ring method=adaptive exp_name=exp_05-11-8 \
    adaptive_n_basis_fcns=4

CUDA_VISIBLE_DEVICES=6 python runner.py -cn ring method=adaptive exp_name=exp_05-11-9 \
    adaptive_n_basis_fcns=9

CUDA_VISIBLE_DEVICES=5 python runner.py -cn ring method=adaptive exp_name=exp_05-11-10 \
    adaptive_n_basis_fcns=20


# mlp exp with 4 layers
CUDA_VISIBLE_DEVICES=7 python runner.py -cn bands method=adaptive exp_name=exp_05-12-1
CUDA_VISIBLE_DEVICES=6 python runner.py -cn ring method=adaptive exp_name=exp_05-12-2
CUDA_VISIBLE_DEVICES=5 python runner.py -cn spiral method=adaptive exp_name=exp_05-12-3
# mlp with 8 layers
CUDA_VISIBLE_DEVICES=4 python runner.py -cn spiral method=adaptive exp_name=exp_05-12-4
CUDA_VISIBLE_DEVICES=5 python runner.py -cn spiral method=adaptive exp_name=exp_05-12-6 seed=9292
# new transformer
CUDA_VISIBLE_DEVICES=7 python runner.py -cn object_detection method=adaptive exp_name=exp_05-12-5 \
    adaptive_n_basis_fcns=64
# mlp with 12 layers
CUDA_VISIBLE_DEVICES=6 python runner.py -cn spiral method=adaptive exp_name=exp_05-12-7
# mlp with 12 layers and skip connection
CUDA_VISIBLE_DEVICES=3 python runner.py -cn spiral method=adaptive exp_name=exp_05-12-8

# CUDA_VISIBLE_DEVICES=6 python runner.py -cn spiral method=mdn exp_name=exp_05-03-2

# CUDA_VISIBLE_DEVICES=5 python runner.py -cn bands method=adaptive exp_name=exp_05-03-3
# CUDA_VISIBLE_DEVICES=4 python runner.py -cn bands method=mdn exp_name=exp_05-03-4

# CUDA_VISIBLE_DEVICES=3 python runner.py -cn ring method=adaptive exp_name=exp_05-03-5
# CUDA_VISIBLE_DEVICES=2 python runner.py -cn ring method=mdn exp_name=exp_05-03-6

# CUDA_VISIBLE_DEVICES=7 python runner.py -cn spiral method=nf exp_name=exp_05-04-12 log_freq=5
# CUDA_VISIBLE_DEVICES=6 python runner.py -cn bands method=nf exp_name=exp_05-04-13 log_freq=5
# CUDA_VISIBLE_DEVICES=5 python runner.py -cn ring method=nf exp_name=exp_05-04-14 log_freq=5

# CUDA_VISIBLE_DEVICES=4 python visualize_posterior.py -cn bands \
#     +adaptive_coeff_ckpt_name=exp_05-08-1_coeff_model.obj \
#     +adaptive_suff_ckpt_name=exp_05-08-1_suff_model.obj \
#     +mdn_ckpt_name=exp_05-08-2_mdn_model.obj \
#     +nf_ckpt_name=exp_05-08-3_nf_model.obj

# CUDA_VISIBLE_DEVICES=4 python visualize_posterior.py -cn ring \
#     +adaptive_coeff_ckpt_name=exp_05-08-4_coeff_model.obj \
#     +adaptive_suff_ckpt_name=exp_05-08-4_suff_model.obj \
#     +mdn_ckpt_name=exp_05-08-5_mdn_model.obj \
#     +nf_ckpt_name=exp_05-08-6_nf_model.obj

# CUDA_VISIBLE_DEVICES=4 python visualize_posterior.py -cn spiral \
#     +adaptive_coeff_ckpt_name=exp_05-08-11_coeff_model.obj \
#     +adaptive_suff_ckpt_name=exp_05-08-11_suff_model.obj \
#     +mdn_ckpt_name=exp_05-08-8_mdn_model.obj \
#     +nf_ckpt_name=exp_05-08-9_nf_model.obj


CUDA_VISIBLE_DEVICES=1 python visualize_basis_fns.py -cn spiral \
    +adaptive_coeff_ckpt_name=exp_05-11-1_coeff_model.obj \
    +adaptive_suff_ckpt_name=exp_05-11-1_suff_model.obj


CUDA_VISIBLE_DEVICES=1 python visualize_basis_fns.py -cn spiral \
    adaptive_use_stereographic_proj_norm=false \
    coeff_model.output_scale=1.0 \
    suff_model.output_scale=1.0 \
    +adaptive_coeff_ckpt_name=exp_05-11-2_coeff_model.obj \
    +adaptive_suff_ckpt_name=exp_05-11-2_suff_model.obj


CUDA_VISIBLE_DEVICES=1 python visualize_basis_fns.py -cn object_detection \
    adaptive_n_basis_fcns=20 \
    +adaptive_coeff_ckpt_name=exp_05-11-3_coeff_model.obj \
    +adaptive_suff_ckpt_name=exp_05-11-3_suff_model.obj

CUDA_VISIBLE_DEVICES=1 python visualize_basis_fns.py -cn object_detection \
    adaptive_n_basis_fcns=9 \
    +adaptive_coeff_ckpt_name=exp_05-11-4_coeff_model.obj \
    +adaptive_suff_ckpt_name=exp_05-11-4_suff_model.obj

CUDA_VISIBLE_DEVICES=1 python visualize_basis_fns.py -cn object_detection \
    adaptive_n_basis_fcns=36 \
    +adaptive_coeff_ckpt_name=exp_05-11-5_coeff_model.obj \
    +adaptive_suff_ckpt_name=exp_05-11-5_suff_model.obj

CUDA_VISIBLE_DEVICES=1 python visualize_basis_fns.py -cn object_detection \
    adaptive_n_basis_fcns=64 \
    +adaptive_coeff_ckpt_name=exp_05-11-6_coeff_model.obj \
    +adaptive_suff_ckpt_name=exp_05-11-6_suff_model.obj


CUDA_VISIBLE_DEVICES=1 python visualize_basis_fns.py -cn ring \
    adaptive_n_basis_fcns=2 \
    +adaptive_coeff_ckpt_name=exp_05-11-7_coeff_model.obj \
    +adaptive_suff_ckpt_name=exp_05-11-7_suff_model.obj

CUDA_VISIBLE_DEVICES=1 python visualize_basis_fns.py -cn ring \
    adaptive_n_basis_fcns=4 \
    +adaptive_coeff_ckpt_name=exp_05-11-8_coeff_model.obj \
    +adaptive_suff_ckpt_name=exp_05-11-8_suff_model.obj

CUDA_VISIBLE_DEVICES=1 python visualize_basis_fns.py -cn ring \
    adaptive_n_basis_fcns=9 \
    +adaptive_coeff_ckpt_name=exp_05-11-9_coeff_model.obj \
    +adaptive_suff_ckpt_name=exp_05-11-9_suff_model.obj

CUDA_VISIBLE_DEVICES=1 python visualize_basis_fns.py -cn ring \
    adaptive_n_basis_fcns=20 \
    +adaptive_coeff_ckpt_name=exp_05-11-10_coeff_model.obj \
    +adaptive_suff_ckpt_name=exp_05-11-10_suff_model.obj


CUDA_VISIBLE_DEVICES=4 python visualize_od_dim_effect.py -cn object_detection \
    +adaptive_coeff_ckpt_1_name=exp_05-11-4_coeff_model.obj \
    +adaptive_suff_ckpt_1_name=exp_05-11-4_suff_model.obj \
    +adaptive_coeff_ckpt_2_name=exp_05-11-3_coeff_model.obj \
    +adaptive_suff_ckpt_2_name=exp_05-11-3_suff_model.obj \
    +adaptive_coeff_ckpt_3_name=exp_05-11-5_coeff_model.obj \
    +adaptive_suff_ckpt_3_name=exp_05-11-5_suff_model.obj \
    +adaptive_coeff_ckpt_4_name=exp_05-11-6_coeff_model.obj \
    +adaptive_suff_ckpt_4_name=exp_05-11-6_suff_model.obj

CUDA_VISIBLE_DEVICES=4 python visualize_ring_dim_effect.py -cn ring \
    +adaptive_coeff_ckpt_1_name=exp_05-11-7_coeff_model.obj \
    +adaptive_suff_ckpt_1_name=exp_05-11-7_suff_model.obj \
    +adaptive_coeff_ckpt_2_name=exp_05-11-8_coeff_model.obj \
    +adaptive_suff_ckpt_2_name=exp_05-11-8_suff_model.obj \
    +adaptive_coeff_ckpt_3_name=exp_05-11-9_coeff_model.obj \
    +adaptive_suff_ckpt_3_name=exp_05-11-9_suff_model.obj \
    +adaptive_coeff_ckpt_4_name=exp_05-11-10_coeff_model.obj \
    +adaptive_suff_ckpt_4_name=exp_05-11-10_suff_model.obj


CUDA_VISIBLE_DEVICES=7 python runner.py -cn high_dim_ring exp_name=exp_05-13-1
CUDA_VISIBLE_DEVICES=6 python runner.py -cn high_dim_ring exp_name=exp_05-13-2 val_grid_one_side_n_pts=50

# use new loss weight
CUDA_VISIBLE_DEVICES=7 python runner.py -cn spiral method=adaptive exp_name=exp_05-16-1
CUDA_VISIBLE_DEVICES=7 python runner.py -cn spiral method=nf exp_name=exp_05-16-2
CUDA_VISIBLE_DEVICES=6 python runner.py -cn spiral method=nf exp_name=exp_05-16-3 nf_model.iters=5


CUDA_VISIBLE_DEVICES=7 python runner.py -cn ring method=adaptive exp_name=exp_05-17-1 \
    adaptive_n_basis_fcns=4


CUDA_VISIBLE_DEVICES=6 python visualize_sampling.py -cn ring \
    method=adaptive \
    adaptive_n_basis_fcns=4 \
    +adaptive_coeff_ckpt_name=exp_05-17-1_coeff_model.obj \
    +adaptive_suff_ckpt_name=exp_05-17-1_suff_model.obj

CUDA_VISIBLE_DEVICES=7 python runner.py -cn bands method=adaptive exp_name=exp_05-19-1
CUDA_VISIBLE_DEVICES=6 python runner.py -cn ring method=adaptive exp_name=exp_05-19-2
CUDA_VISIBLE_DEVICES=3 python runner.py -cn spiral method=adaptive exp_name=exp_05-19-3


CUDA_VISIBLE_DEVICES=2 python visualize_sampling.py -cn bands \
    method=adaptive \
    +adaptive_coeff_ckpt_name=exp_05-19-1_coeff_model.obj \
    +adaptive_suff_ckpt_name=exp_05-19-1_suff_model.obj

CUDA_VISIBLE_DEVICES=2 python visualize_sampling.py -cn ring \
    method=adaptive \
    +adaptive_coeff_ckpt_name=exp_05-19-2_coeff_model.obj \
    +adaptive_suff_ckpt_name=exp_05-19-2_suff_model.obj

CUDA_VISIBLE_DEVICES=2 python visualize_sampling.py -cn spiral \
    method=adaptive \
    +adaptive_coeff_ckpt_name=exp_05-19-3_coeff_model.obj \
    +adaptive_suff_ckpt_name=exp_05-19-3_suff_model.obj

# use uniform spiral
CUDA_VISIBLE_DEVICES=7 python runner.py -cn spiral method=adaptive exp_name=exp_05-21-1 adaptive_use_loss_weight=false
# use loss weight but remove 0.1 +
CUDA_VISIBLE_DEVICES=6 python runner.py -cn spiral method=adaptive exp_name=exp_05-21-2 
# use uniform spiral; n_s_pts 1000 -> 5000
CUDA_VISIBLE_DEVICES=5 python runner.py -cn spiral method=adaptive exp_name=exp_05-21-3 adaptive_use_loss_weight=false


CUDA_VISIBLE_DEVICES=7 python runner.py -cn high_dim_ring exp_name=exp_05-22-1 \
    val_grid_one_side_n_pts=50 \
    adaptive_n_basis_fcns=200 \
    coord_dim=50
CUDA_VISIBLE_DEVICES=5 python runner.py -cn high_dim_ring exp_name=exp_05-22-2 \
    val_grid_one_side_n_pts=50 \
    adaptive_n_basis_fcns=200 \
    coord_dim=50 \
    coeff_model.hidden_dim=512 \
    suff_model.hidden_dim=512
CUDA_VISIBLE_DEVICES=3 python runner.py -cn high_dim_ring exp_name=exp_05-22-3 \
    val_grid_one_side_n_pts=50 \
    adaptive_n_basis_fcns=200 \
    coord_dim=50 \
    coeff_model.hidden_dim=512 \
    coeff_model.sequence_len=16 \
    suff_model.hidden_dim=512 \
    suff_model.sequence_len=16

CUDA_VISIBLE_DEVICES=6 python visualize_high_dim.py \
    val_grid_one_side_n_pts=50 \
    adaptive_n_basis_fcns=200 \
    coord_dim=50 \
    coeff_model.hidden_dim=512 \
    coeff_model.sequence_len=16 \
    suff_model.hidden_dim=512 \
    suff_model.sequence_len=16 \
    +adaptive_coeff_ckpt_name=exp_05-22-3_coeff_model.obj \
    +adaptive_suff_ckpt_name=exp_05-22-3_suff_model.obj


CUDA_VISIBLE_DEVICES=7 python runner.py -cn ring_ranking exp_name=exp_08-10-1
CUDA_VISIBLE_DEVICES=7 python runner.py -cn ring_ranking exp_name=exp_08-11-1 adaptive_output_scale=5.0
CUDA_VISIBLE_DEVICES=6 python runner.py -cn ring_ranking exp_name=exp_08-11-2 adaptive_output_scale=2.0
CUDA_VISIBLE_DEVICES=5 python runner.py -cn ring_ranking exp_name=exp_08-11-3 adaptive_output_scale=1.0
CUDA_VISIBLE_DEVICES=4 python runner.py -cn ring_ranking exp_name=exp_08-11-4 adaptive_output_scale=3.0 adaptive_n_basis_fcns=3
