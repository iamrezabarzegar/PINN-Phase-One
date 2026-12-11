# PINN Phase One: a physics-informed network for a first-order ODE

A small PyTorch network that learns the solution of $u'(t) = \cos(2\pi t)$ with $u(0) = 1$ from the equation alone: no values of the solution enter the training loss. This is the first phase of my Fluid Mechanics I course project. The second phase applies the same method to [steady flow in a pipe](https://github.com/iamrezabarzegar/PINN-for-Pipe-Flow-Analysis).

![Exact solution (blue) and network prediction (red, dashed) of du/dt = cos(2πt) with u(0) = 1 on 0 ≤ t ≤ 1](docs/images/ode-solution-vs-exact.png)

*The exact solution and the trained network on 0 ≤ t ≤ 1, as saved in the course notebook.*

## The problem

I chose an initial-value problem with a closed-form answer, so that every number the network produced could be checked:

$$\frac{du}{dt} = \cos(2\pi t), \qquad u(0) = 1, \qquad 0 \le t \le 1.$$

Integrating once gives the exact solution

$$u(t) = 1 + \frac{\sin(2\pi t)}{2\pi}.$$

Training sees only the equation and the initial condition. I used the exact solution afterwards, to measure the error.

## How it works

The network $\hat{u}(t;\theta)$ maps $t$ to one output through two hidden layers of 20 neurons with tanh activations (the `PINN` class in `main.py`). PyTorch's automatic differentiation gives $d\hat{u}/dt$ at any $t$, so the equation can be written directly into the loss:

$$\mathcal{L}(\theta) = \frac{1}{N}\sum_{i=1}^{N}\left(\frac{d\hat{u}}{dt}(t_i) - \cos(2\pi t_i)\right)^2 + \left(\hat{u}(0) - 1\right)^2 .$$

The first term is the mean squared residual of the ODE at $N = 50$ equally spaced collocation points on $[0, 1]$. The second term enforces the initial condition. I trained with full-batch stochastic gradient descent, a learning rate of 0.01 and 3,000 epochs, with the PyTorch seed fixed at 0.

| Setting | Value |
|---|---|
| Network | 1 input, 2 hidden layers of 20 tanh neurons, 1 output |
| Collocation points | 50, equally spaced on $[0, 1]$, fixed during training |
| Optimizer | SGD, learning rate 0.01, full batch |
| Epochs | 3,000 |
| Seed | `torch.manual_seed(0)` |

## Results

The script is deterministic with its fixed seed, so a rerun reproduces the notebook almost to the last printed digit.

| Quantity | Value |
|---|---|
| Final loss printed in the course notebook (September 2025) | 1.460090 × 10⁻³ |
| Final loss of my rerun of `main.py` (11 December 2026) | 1.460093 × 10⁻³ |
| RMSE against the exact solution at 200 equally spaced points | 2.29 × 10⁻³ |
| Largest absolute error at those 200 points | 4.30 × 10⁻³ |
| Training time for 3,000 epochs | 9.2 s |

The rerun used Python 3.11 and the CPU build of PyTorch 2.15.0 with 4 threads on Linux. Relative to the solution itself, which stays between 0.84 and 1.16, the RMSE is about 0.2%.

![Total training loss on a log scale over 3,000 epochs, flat near 0.5 until about epoch 1,500, then falling to about 0.0015](docs/images/ode-loss-history.png)

*Total loss at every epoch of the rerun. The dashed line is the loss of the constant guess u = 1.*

The loss history has a long plateau. From epoch 50 to epoch 1,400 the loss stayed between 0.41 and 0.51. The constant function $u = 1$ explains that level: it satisfies the initial condition exactly and leaves the residual $-\cos(2\pi t)$, whose mean square over the 50 collocation points is 0.51. The network left the plateau around epoch 1,500. The loss fell below 0.1 at epoch 1,676 and below 0.01 at epoch 1,861.

## Running it

```bash
python -m pip install -r requirements.txt
python main.py
```

The script prints the loss every 500 epochs and then shows the comparison plot. Training took 9 s on a 4-thread CPU in my rerun. On a machine without an NVIDIA GPU, the CPU build of PyTorch is a much smaller download:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy matplotlib
```

[The notebook](PINN_Phase_1_Reza_Barzegar_.ipynb) contains the same code split into cells, with my explanations of neural networks and the PINN loss, and the saved output. It runs in Jupyter or Google Colab.

## Project layout

```
main.py                              the training script
PINN_Phase_1_Reza_Barzegar_.ipynb    course notebook with explanations and saved output
requirements.txt                     Python dependencies
docs/                                project report (PDF and Word) and README images
LICENSE                              MIT license
```

## Limitations

- The problem is one linear ODE with a known solution on one interval, solved with one network size. It shows how a physics-informed loss works, not how the method performs on harder problems.
- The 50 collocation points are fixed. I measured the error between them at 200 evaluation points, not over a continuous range.
- Plain SGD spent about half of the 3,000 epochs on the plateau of the constant guess. I did not compare other optimizers or learning rates.
- The PINN schematic in the notebook labels the hidden layer with 32 neurons. The code uses two hidden layers of 20.

## Report

The project report covers this phase and the pipe-flow phase, with the equations, the rerun above and the pipe-flow results: [PDF](docs/PINNs%20for%20an%20ODE%20and%20Pipe%20Flow%20-%20Project%20Report.pdf) · [Word](docs/PINNs%20for%20an%20ODE%20and%20Pipe%20Flow%20-%20Project%20Report.docx). The same report is filed in the [pipe-flow repository](https://github.com/iamrezabarzegar/PINN-for-Pipe-Flow-Analysis).

Course: Fluid Mechanics I (instructor: Mohamad Sadeq Karimi), Sharif University of Technology, September 2025.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).

---

Reza Barzegar, B.Sc. student in Mechanical Engineering, Sharif University of Technology
