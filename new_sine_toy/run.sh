CUDA_VISIBLE_DEVICES=7 python runner.py -cn sine_toy method=adaptive exp_name=exp_05-07-1
CUDA_VISIBLE_DEVICES=6 python runner.py -cn sine_toy method=mdn exp_name=exp_05-07-2
CUDA_VISIBLE_DEVICES=4 python runner.py -cn sine_toy method=nf exp_name=exp_05-07-3
