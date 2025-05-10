#!/bin/bash

function print_info() {
  echo -e "\033[1;34m[INFO]\033[0m $1"
}

function print_warn() {
  echo -e "\033[1;33m[WARNING]\033[0m $1"
}

function print_error() {
  echo -e "\033[1;31m[ERROR]\033[0m $1"
}

method=$1
cuda_device=$2
print_info "method ${method} on device cuda:${cuda_device}"

print_info "go to ald-vi/new_sine_toy"
cd ~/ald-vi/new_sine_toy

function run_exp() {
    seed=$1
    method=$2
    exp_name=$3
    cuda_device=$4

    {
        set -e
        print_info "training starts"
        CUDA_VISIBLE_DEVICES=${cuda_device} python runner.py -cn sine_toy \
            method=${method} \
            exp_name=${exp_name} \
            seed=${seed} \
            total_epochs=50
        print_info "training ends"
    } > logs/${exp_name}.log 2>&1
}

seeds=(1010 2020 3030 4040 5050 6060 7070 8080 9090 1111 2222 3333 4444 5555 6666 7777 8888 9999 7272 8282)
for i in "${!seeds[@]}"; do
    seed="${seeds[i]}"
    print_info "run the seed ${seed}"
    exp_name="${method}_exp_$(date +"%m-%d")-seed_${seed}"
    run_exp "${seed}" "${method}" "${exp_name}" "${cuda_device}"
done

print_info "done"
