import json
from pathlib import Path

import numpy as np

# Run the notebook's own imports and definitions, not its training cells
nb = {}
for cell in json.loads(Path(__file__).parents[1].joinpath("Deep_Learning_Model.ipynb").read_text())["cells"]:
    source = "".join(cell["source"])
    if cell["cell_type"] == "code" and source.startswith(("import ", "def ")):
        exec(source, nb)

DIMS = [2, 20, 7, 5, 1]
ACTIVATIONS = ["tanh", "tanh", "tanh", "sigmoid"]


def data():
    X, Y = nb["make_moons"](n_samples=200, noise=0.1, random_state=1)
    return X.T, Y.reshape(1, -1)


def test_forward_shapes():
    X, _ = data()
    A, caches = nb["full_forward_propagation"](X, nb["set_parameters"](DIMS), ACTIVATIONS)
    assert A.shape == (1, 200)
    assert [Z.shape for _, Z, _ in caches] == [(20, 200), (7, 200), (5, 200), (1, 200)]


def test_gradients_match_numerical_ones():
    X, Y = data()
    parameters = nb["set_parameters"](DIMS)

    def loss():
        return nb["cost"](nb["full_forward_propagation"](X, parameters, ACTIVATIONS)[0], Y)

    A, caches = nb["full_forward_propagation"](X, parameters, ACTIVATIONS)
    grads = nb["Backward_propagation"](A, Y, caches, ACTIVATIONS)
    for name, values in parameters.items():
        index = (0, 0)
        start = values[index]
        values[index] = start + 1e-6
        up = loss()
        values[index] = start - 1e-6
        down = loss()
        values[index] = start
        assert np.isclose((up - down) / 2e-6, grads["d" + name][index], rtol=1e-4, atol=1e-7), name


def test_network_learns():
    X, Y = data()
    parameters, costs = nb["train"](X, Y, DIMS, ACTIVATIONS, 3000)
    A, _ = nb["full_forward_propagation"](X, parameters, ACTIVATIONS)
    assert costs[-1] < 0.3
    assert np.mean((A > 0.5) == Y) > 0.9
