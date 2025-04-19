First create a virtual environment. This is tricky because we utilize both JAX and torch, which both need to be compiled with CUDA. The current `pyproject.toml` and `poetry.lock` should work at installing both when you create the virtual environment.

```
poetry install
```

The command above should be all that is needed to create the virtual environment. I recommend having `POETRY_VIRTUALENVS_IN_PROJECT=true` in your environment so that you get a `.venv` folder in your directory like you're used to.


To run a given experiment, navigate to the folder. It's ad hoc right now, I have simply but some commands/configurations you should run in the `runner.sh` files. We can summarize as follows:

- In `object_detection`:
    -  We have to use the `transformer` network architecture, as this is a complex problem.
    -  We have implemented a mixture density network (MDN), aka Mixture of Gaussians.
    -  We have implemented our procedure, adaptive ALD-VI, where the sufficient statistics are adaptively learned. 

- In `sine_toy`:
    -  We use a basic network architecture for this simple problem, no need to tune or compare to different ones.
    -  We use the B-Spline version of ALD-VI, don't need adaptive version for a 1D problem. 
    -  Also have mixture of Gaussians implemented for MDN.

- In `two_dim_examples`, there are three different subproblems:
    -  The `bands` subproblem has a posterior that looks like two parallel bands.
        - We have both `mdn` and `adaptive` versions implemented
        - We have `mlp` and `transformer` architectures implemented.
        - Toggle between these in the config, see `runner.sh` examples.
    -  The `ring` subproblem has a posterior that looks like a ring.
        - We have both `mdn` and `adaptive` versions implemented
        - We have `mlp` and `transformer` architectures implemented.
        - Toggle between these in the config, see `runner.sh` examples.
    -  The `spiral` subproblem has a posterior that looks like a snail shell.
        - We have both `mdn` and `adaptive` versions implemented
        - We only use `transformer` architecture as multilayer perceptron is not complex enough.
        - Toggle between these in the config, see `runner.sh` examples.


Ideally, there is a 4th example based on BLISS that uses B-Spline and MDN to estimate redshift posteriors. We were fiddling with this in the `old/redshift` folder, but this is now integrated into `bliss` so you can ignore the `old/redshift` folder. I'll keep working on this experiment for now, as there's a bit more work to do.

All the experiments should be able to be run from the main script. Figures and model weights should be logged to a `logs` folder within each directory; these are timestamped, so the size of the weights could add up quickly if you do many runs, so watch out. We also add information about the method (`adaptive` or `mdn`) and network (`transformer` or `mlp`) is also added to the log string.

Choosing a GPU in JAX seems a bit less straightforward than in `torch` to me. By default, it just uses all GPUs available. I've only added functionality to choose a GPU at the top of the main script in each directory via the `os.environ["CUDA_VISIBLE_DEVICES"] = "7"` environment variable. There's probably a better way to do this.







