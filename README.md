# PINN for a First-Order ODE

This is Phase 1 of my Fluid Mechanics I course project at Sharif University of Technology, September 2025. I used a physics-informed neural network (PINN) to solve $u'(t)=\cos(2\pi t)$ on $0\le t\le1$ with $u(0)=1$. The exact solution is $u(t)=1+\sin(2\pi t)/(2\pi)$.

## Method and results

The PyTorch network has two tanh hidden layers of 20 neurons. Automatic differentiation gives the derivative of the network's prediction. The loss is the mean squared ODE residual at 50 equally spaced points plus the squared error at the initial point. Training uses full-batch SGD with a learning rate of 0.01 for 3,000 epochs and a PyTorch seed of 0.

The notebook records a final printed loss of 0.001460090. A fresh CPU run gave a final printed loss of 0.001460092 and an RMSE of 0.00229 against the exact solution at 200 equally spaced evaluation points. The exact solution is used for evaluation.

## Run

Install the dependencies and run the standalone script from the repository root.

```sh
python -m pip install torch numpy matplotlib
python main.py
```

The script prints the training loss and plots the predicted and exact curves. [The notebook](PINN_Phase_1_Reza_Barzegar_.ipynb) contains the same setup and saved output.

## Course project

[Phase 2, axisymmetric pipe flow](https://github.com/iamrezabarzegar/PINN-for-Pipe-Flow-Analysis), uses continuity and momentum residuals to predict the velocity and pressure fields of a pipe flow.

[Course project report (PDF)](docs/PINNs%20for%20an%20ODE%20and%20Pipe%20Flow%20-%20Project%20Report.pdf) · [Word version](docs/PINNs%20for%20an%20ODE%20and%20Pipe%20Flow%20-%20Project%20Report.docx)

## License

This project is open-source and available under the MIT License.
