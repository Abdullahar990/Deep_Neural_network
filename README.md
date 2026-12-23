# Deep neural network from scratch

A neural network written with NumPy only: forward pass, backward pass and gradient descent, with layers of 2, 20, 7, 5 and 1 units. It is trained on the synthetic `make_moons` data.

**More:** https://m-abdullah-ab.vercel.app/notebooks

![Cost over training, from the saved run](output.png)

Saved run (10,000 iterations, learning rate 0.3, Xavier initialisation, `random_state=1`): final cost **0.0001**, training accuracy **1.000**. This is accuracy on the training data only; there is no test set.

## Run it

```sh
pip install -r requirements.txt jupyter
jupyter notebook Deep_Learning_Model.ipynb
```

## Tests

```sh
pip install pytest
pytest
```

Tested: forward shapes, gradients against numerical ones, and that the network learns. CI also runs the whole notebook.

## Limits

- Synthetic data with little noise, so a high training accuracy says nothing about new data.
