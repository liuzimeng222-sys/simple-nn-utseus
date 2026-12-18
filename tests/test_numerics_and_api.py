"""Check public imports and numerical behavior relevant to packaging reuse."""
import numpy as np
import pytest
import pandas as pd
import simple_nn_utseus as package
from simple_nn_utseus import Dense, Sigmoid, softmax, softmax_crossentropy_with_logits


def test_public_import_routes():
    from simple_nn_utseus.layers import Dense as from_subpackage
    from simple_nn_utseus.layers.dense import Dense as from_module
    assert Dense is from_subpackage is from_module
    assert package.__version__ == '0.1.0'
    assert '_utils' not in package.__all__


def test_dense_input_gradient_uses_old_weights():
    layer = Dense(2, 2, learning_rate=0.1)
    layer.weights = np.array([[1., 2.], [3., 4.]])
    x, dy = np.array([[1., 2.]]), np.array([[2., 3.]])
    old = layer.weights.copy()
    layer.forward(x)
    dx = layer.backward(dy)
    np.testing.assert_allclose(dx, dy @ old.T)
    np.testing.assert_allclose(layer.weights, old - 0.1 * x.T @ dy)


def test_extreme_softmax_and_loss():
    logits = np.array([[1000., 0., -1000.]])
    loss, grad = softmax_crossentropy_with_logits(logits, np.array([2]))
    assert loss == pytest.approx(2000.)
    assert np.isfinite(grad).all()
    np.testing.assert_allclose(softmax(logits).sum(axis=1), 1)
    np.testing.assert_allclose(softmax(logits), softmax(logits + 1000))


def test_crossentropy_gradient_by_finite_difference():
    logits = np.array([[.2, -.4, .8], [-.1, .7, .3]])
    labels = np.array([2, 0])
    _, analytic = softmax_crossentropy_with_logits(logits, labels)
    numerical = np.empty_like(logits)
    for index in np.ndindex(logits.shape):
        plus, minus = logits.copy(), logits.copy()
        plus[index] += 1e-6
        minus[index] -= 1e-6
        numerical[index] = (softmax_crossentropy_with_logits(plus, labels)[0] -
                            softmax_crossentropy_with_logits(minus, labels)[0]) / 2e-6
    np.testing.assert_allclose(analytic, numerical, atol=1e-8)


def test_stable_sigmoid():
    with np.errstate(over='raise', invalid='raise'):
        np.testing.assert_allclose(Sigmoid().forward(np.array([-1000.,0.,1000.])), [0,.5,1])


@pytest.mark.parametrize('header', [False, True])
def test_loader_preserves_rows_and_does_not_reset_global_rng(tmp_path, header):
    a = np.zeros((20,785)); a[:,0] = np.arange(20) % 10
    a[:,1] = np.arange(20)
    frame = pd.DataFrame(a, columns=['label']+[f'pixel{i}' for i in range(784)])
    train, test = tmp_path/'train.csv', tmp_path/'test.csv'
    frame.to_csv(train,index=False,header=header)
    frame.iloc[:5].to_csv(test,index=False,header=header)
    np.random.seed(12); expected = np.random.rand()
    np.random.seed(12)
    X, y, Xv, yv, Xt, yt = package.load_mnist_from_csv(train,test,val_split=.2)
    assert (len(X),len(Xv),len(Xt)) == (16,4,5)
    assert np.random.rand() == expected
    recovered = np.rint(np.concatenate([X[:,0],Xv[:,0]])*255).astype(int)
    assert sorted(recovered) == list(range(20))
