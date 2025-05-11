CUDA_VISIBLE_DEVICES=7 python runner.py -cn spiral method=adaptive exp_name=exp_05-10-1
CUDA_VISIBLE_DEVICES=6 python runner.py -cn spiral method=mdn exp_name=exp_05-03-2

CUDA_VISIBLE_DEVICES=5 python runner.py -cn bands method=adaptive exp_name=exp_05-03-3
CUDA_VISIBLE_DEVICES=4 python runner.py -cn bands method=mdn exp_name=exp_05-03-4

CUDA_VISIBLE_DEVICES=3 python runner.py -cn ring method=adaptive exp_name=exp_05-03-5
CUDA_VISIBLE_DEVICES=2 python runner.py -cn ring method=mdn exp_name=exp_05-03-6

CUDA_VISIBLE_DEVICES=7 python runner.py -cn spiral method=nf exp_name=exp_05-04-12 log_freq=5
CUDA_VISIBLE_DEVICES=6 python runner.py -cn bands method=nf exp_name=exp_05-04-13 log_freq=5
CUDA_VISIBLE_DEVICES=5 python runner.py -cn ring method=nf exp_name=exp_05-04-14 log_freq=5

CUDA_VISIBLE_DEVICES=4 python visualize.py -cn bands \
    +adaptive_coeff_ckpt_name=exp_05-08-1_coeff_model.obj \
    +adaptive_suff_ckpt_name=exp_05-08-1_suff_model.obj \
    +mdn_ckpt_name=exp_05-08-2_mdn_model.obj \
    +nf_ckpt_name=exp_05-08-3_nf_model.obj

CUDA_VISIBLE_DEVICES=4 python visualize.py -cn ring \
    +adaptive_coeff_ckpt_name=exp_05-08-4_coeff_model.obj \
    +adaptive_suff_ckpt_name=exp_05-08-4_suff_model.obj \
    +mdn_ckpt_name=exp_05-08-5_mdn_model.obj \
    +nf_ckpt_name=exp_05-08-6_nf_model.obj

CUDA_VISIBLE_DEVICES=4 python visualize.py -cn spiral \
    +adaptive_coeff_ckpt_name=exp_05-08-11_coeff_model.obj \
    +adaptive_suff_ckpt_name=exp_05-08-11_suff_model.obj \
    +mdn_ckpt_name=exp_05-08-8_mdn_model.obj \
    +nf_ckpt_name=exp_05-08-9_nf_model.obj
