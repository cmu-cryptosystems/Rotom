"""Every plan the search keeps for a rolled ct-pt matmul lowers and is right.

The search returns its cheapest plan, so a plan that ranks second is never
run by the other tests, yet a different cost weighting can pick it.
"""

import numpy as np
import pytest

from assignment.assignment import LayoutAssignment
from backends.toy import Toy
from frontends.tensor import TensorTerm
from lower.lower import Lower
from tests.test_util import get_default_args
from util.layout_util import apply_layout


@pytest.mark.parametrize("rows,mid,n", [(16, 8, 64), (32, 16, 256), (64, 32, 1024)])
def test_every_kept_plan_matches_the_matmul(rows, mid, n):
    rng = np.random.default_rng(0)
    inputs = {
        "a": rng.integers(0, 2, size=(rows, mid)),
        "b": rng.integers(0, 2, size=(mid, rows)),
    }
    term = TensorTerm.Tensor("a", [rows, mid], True) @ TensorTerm.Tensor(
        "b", [mid, rows], False
    )
    args = get_default_args()
    args.n, args.rolls, args.backend = n, True, "toy"

    search = LayoutAssignment(term, args)
    search.run()
    layouts = list(search.kernels[term])
    assert any(len(layout.ct_dims) > 1 for layout in layouts)

    value = term.eval(inputs)
    for layout in layouts:
        kernel = search.combine_kernels(search.kernels[term][layout])
        results = Toy(Lower(kernel).run(), inputs, args).run()
        expected = apply_layout(value, kernel.layout)
        assert len(expected) == len(results), layout.layout_str()
        for want, got in zip(expected, results):
            assert np.allclose(want, got, rtol=1e-2, atol=1e-2), layout.layout_str()
