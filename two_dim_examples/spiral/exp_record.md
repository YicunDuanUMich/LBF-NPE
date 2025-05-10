### 04-27

1. adamw lr 1e-5; angle_repeat=100; basis_fn=20
2. adamw lr 1e-5; angle_repeat=1; basis_fn=20
3. sgd lr 1e-5; angle_repeat=1; basis_fn=20
4. sgd lr 1e-4; angle_repeat=1; basis_fn=20
5. sgd lr 1e-3; angle_repeat=1; basis_fn=20
6. adamw lr 1e-5; angle_repeat=1; basis_fn=20; val_steps -3 to 3
7. adamw lr 1e-5; angle_repeat=1; basis_fn=20; val_steps -3 to 3; change nn architecture (sequence_len=8)
8. adamw lr 1e-5; angle_repeat=100; basis_fn=20; val_steps -3 to 3; change nn architecture (sequence_len=8)
9. adamw lr 1e-5; angle_repeat=1; basis_fn=20; val_steps -3 to 3; change nn architecture (sequence_len=8); nn hidden dim = 256; nn layers = 8;


### 04-28

1. adamw lr 1e-5; angle_repeat=1; basis_fn=20; val_steps -3 to 3; train mlp
2. adamw lr 1e-5; angle_repeat=1; basis_fn=20; val_steps -3 to 3; train mlp; use stereographic projection
3. adamw lr 1e-3; angle_repeat=1; basis_fn=20; val_steps -3 to 3; train mlp; use stereographic projection
4. adamw lr 1e-3; angle_repeat=1; basis_fn=49; val_steps -3 to 3; train mlp; use stereographic projection
5. adamw lr 1e-3; angle_repeat=1; basis_fn=20; val_steps -3 to 3; train mlp; use stereographic projection; output_scale=3
6. adamw lr 1e-3; angle_repeat=1; basis_fn=20; val_steps -3 to 3; train mlp; use stereographic projection; output_scale=2
7. adamw lr 1e-3; angle_repeat=1; basis_fn=64; val_steps -3 to 3; train mlp; use stereographic projection; output_scale=2
8. adamw lr 1e-4; angle_repeat=1; basis_fn=64; val_steps -3 to 3; train mlp; use stereographic projection; output_scale=2
9. adamw lr 1e-5; angle_repeat=1; basis_fn=64; val_steps -3 to 3; train mlp; use stereographic projection; output_scale=2
10. adamw lr 1e-5; angle_repeat=1; basis_fn=64; val_steps -3 to 3; train transformer; use stereographic projection; output_scale=2
11. adamw lr 1e-5; angle_repeat=1; basis_fn=64; val_steps -3 to 3; train new transformer; use stereographic projection; output_scale=2
12. adamw lr 1e-5; angle_repeat=1; basis_fn=64; val_steps -3 to 3; train new transformer (fix skip connection); use stereographic projection; output_scale=2
13. adamw lr 1e-5; angle_repeat=1; basis_fn=64; val_steps -3 to 3; train new transformer (fix skip connection); use stereographic projection; output_scale=2; try loss weight
14. adamw lr 1e-5; angle_repeat=1; basis_fn=64; val_steps -3 to 3; train new transformer (fix skip connection); use stereographic projection; output_scale=3; try loss weight


### 05-02

1. use stereographic projection
2. don't use stereographic projection
3. use stereographic projection; basis_fn=64
4. don't use stereographic projection; basis_fn=64

### 05-03

1. spiral; adaptive w/ loss weight
2. spiral; mdn
3. bands; adaptive w/ loss weight
4. bands; mdn
5. ring; adaptive w/ loss weight
6. ring; mdn
7. bands; adaptive w/o loss weight
8. ring; adaptive w/o loss weight

### 05-04

(1-5: spiral)
1. nf; lr=1e-4
2. nf; lr=1e-5
3. nf; lr=1e-3
4. nf; lr=1e-5; iters=10
5. nf; lr=1e-5; iters=20; hidden_dim=64

6. nf; lr=1e-5; iters=10; bands
7. nf; lr=1e-5; iters=10; ring

(use more sample during val)
8. nf; lr=1e-5; iters=10; bands
9. nf; lr=1e-5; iters=10; ring
10. nf; lr=1e-5; iters=10; spiral

(set grid to bins' centers)
11. nf; lr=1e-5, iters=10, spiral


(continuous)
12. nf; spiral
13. nf; bands
14. nf; ring


### 05-08

1. adaptive, bands
2. mdn, bands
3. nf, bands

4. adaptive, ring
5. mdn, ring
6. nf, ring

7. adaptive, spiral
8. mdn, spiral
9. nf, spiral
10. adaptive, spiral, without normalization
11. adaptive, spiral, output_scale=2.0