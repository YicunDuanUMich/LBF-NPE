CUDA_VISIBLE_DEVICES=7 python spiral.py model=transformer method=adaptive
CUDA_VISIBLE_DEVICES=5 python spiral.py model=transformer method=mdn
CUDA_VISIBLE_DEVICES=4 python spiral.py -cn spiral_debug model=transformer method=adaptive
CUDA_VISIBLE_DEVICES=7 python spiral.py model=mlp method=adaptive