import pytest
from src import calculator

def test_fun1():
    assert calculator.fun1(2, 3) == 5
    assert calculator.fun1(5,0) == 5
    assert calculator.fun1 (-1, 1) == 0
    assert calculator.fun1 (-1, -1) == -2


def test_fun2():
    assert calculator.fun2(2, 3) == -1
    assert calculator.fun2(5,0) == 5
    assert calculator.fun2 (-1, 1) == -2
    assert calculator.fun2 (-1, -1) == 0

def test_fun3():
    assert calculator.fun3(2, 3) == 6
    assert calculator.fun3(5,0) == 0
    assert calculator.fun3 (-1, 1) == -1
    
    assert calculator.fun3 (-1, -1) == 1

def test_fun4():
    assert calculator.fun4(2, 3, 5) == 10
    assert calculator.fun4(5,0, -1) == 4
    assert calculator.fun4 (-1, -1, -1) == -3
    
    assert calculator.fun4 (-1, -1, 100) == 98


# These three close a real gap: fun1/fun2/fun3 each raise ValueError for
# non-numeric input, but neither original test file ever exercised that
# branch, so it ran untested in every CI run.
def test_fun1_rejects_non_numeric():
    with pytest.raises(ValueError):
        calculator.fun1("2", 3)


def test_fun2_rejects_non_numeric():
    with pytest.raises(ValueError):
        calculator.fun2(2, None)


def test_fun3_rejects_non_numeric():
    with pytest.raises(ValueError):
        calculator.fun3([2], 3)

