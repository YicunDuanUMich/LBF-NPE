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

