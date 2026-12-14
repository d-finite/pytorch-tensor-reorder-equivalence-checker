from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import z3

from torch_reorder.check import compare, shapes
from torch_reorder.frontend import Program
from torch_reorder.layout import Unsupported
from torch_reorder.proof import Witness

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def expression(body):
    return Program.parse(f"def f(x):\n    return {body}", "f")


def pair(a, b="x", spec="2,3,4"):
    return compare(expression(a), expression(b), spec)


class Domains(TestCase):
    def test_product_in_order(self):
        self.assertEqual(shapes("1:2, 2:5:2"), ((1, 2), (1, 4), (2, 2), (2, 4)))
        self.assertEqual(shapes("2:2"), ((2,),))

    def test_excludes_empty_domains_and_unbounded_work(self):
        for invalid in (
            "",
            "0",
            "-1",
            "3:2",
            "1:2:0",
            "1:2:3:4",
            "1,",
            "B,2",
            "1:4097",
            "1:100,1:100",
            str(2**63),
            "1," * 64 + "1",
        ):
            with self.subTest(spec=invalid), self.assertRaises(ValueError):
                shapes(invalid)
        with self.assertRaises(ValueError):
            compare(expression("x"), expression("x"), "1", timeout_ms=0)


class Equivalence(TestCase):
    def test_attention_first_difference(self):
        source = (EXAMPLES / "attention.py").read_text()
        left = Program.parse(source, "split")
        right = Program.parse(source, "direct")
        self.assertEqual(compare(left, right, "1,1,4").status, "equivalent")
        result = compare(left, right, "1,3:8,4")
        self.assertEqual((result.examined, result.total), (1, 6))
        self.assertEqual(result.kind, "values")
        self.assertEqual(result.witness, Witness((0, 0, 1, 0), (0, 1, 0), (0, 0, 2)))

    def test_index_maps_include_older_copies(self):
        changed = "x.flatten().reshape(3,8).transpose(0,1).contiguous().reshape(2,3,4)"
        self.assertEqual(pair(changed).kind, "values")
        undone = changed + ".reshape(8,3).transpose(0,1).reshape(2,3,4)"
        self.assertEqual(pair(undone).status, "equivalent")

    def test_different_copy_boundaries_need_no_solver(self):
        def swaps(*axes):
            return "x" + "".join(f".transpose({i},{i + 1}).contiguous()" for i in axes)

        with patch("torch_reorder.proof.z3.Optimize") as optimize:
            disjoint = pair(swaps(0, 2), swaps(2, 0), "10,20,30,40")
            reversal = pair(swaps(0, 1, 0), swaps(1, 0, 1), "100,200,300")
            self.assertEqual((disjoint.status, reversal.status), ("equivalent", "equivalent"))
            optimize.assert_not_called()
        # Adjacent swaps do not commute, even when all axis lengths coincide.
        self.assertEqual(pair(swaps(0, 1), swaps(1, 0), "3,3,3").kind, "values")

    def test_crossing_factors_keep_both_maps(self):
        a = expression("x.transpose(0,1).contiguous().view(2,3).transpose(0,1)")
        self.assertEqual(len(a.run((2, 3)).mapping), 2)
        result = compare(a, expression("x.reshape(3,2)"), "2,3")
        self.assertEqual(result.witness, Witness((0, 1), (1, 1), (0, 1)))

    def test_realistic_window_round_trip(self):
        source = (EXAMPLES / "windows.py").read_text()
        self.assertEqual(
            compare(
                Program.parse(source, "untouched"),
                Program.parse(source, "round_trip"),
                "8,224,224,96",
                timeout_ms=1000,
            ).status,
            "equivalent",
        )

    def test_shared_output_digits_keep_the_first_window_mismatch(self):
        source = (EXAMPLES / "windows.py").read_text()
        a = Program.parse(source, "windows")
        b = Program.parse(source, "column_first")
        result = compare(a, b, "8,224,224,96")
        self.assertEqual(result.witness, Witness((0, 1, 0), (0, 0, 1, 0), (0, 1, 0, 0)))

    def test_shape_change_without_reordering(self):
        self.assertEqual(pair("x.flatten(1)").kind, "shape")
        self.assertEqual(pair("x.flatten(1)", "x.view([2,-1])").status, "equivalent")

    def test_validity_difference_includes_source_location(self):
        result = pair("x.transpose(1,2).view(2,12)", "x.transpose(1,2).reshape(2,12)")
        self.assertEqual(result.kind, "validity")
        self.assertIn("left: <input>:2:", result.reason)
        self.assertEqual(result.right_shape, (2, 12))

    def test_invalid_operators(self):
        for expr in (
            "x.view(7,-1)",
            "x.reshape(24,0)",
            "x.reshape(-1,2,-1)",
            "x.permute(2,0,0)",
            "x.transpose(-4,0)",
            "x.flatten(2,1)",
            "x.unflatten(1, (2,-1))",
            "x.unflatten(0, ())",
            "x.squeeze(-4)",
            "x.unsqueeze(4)",
            "x.moveaxis(3,1)",
        ):
            with self.subTest(expr=expr):
                self.assertEqual(pair("x", expr).kind, "validity")

    def test_both_invalid_cannot_pass(self):
        r = pair("x.reshape(7)", "x.view(7)")
        self.assertEqual(r.status, "unknown")
        self.assertIn("both sides invalid", r.reason)

    def test_singletons_allow_view_across_transpose(self):
        result = pair("x.transpose(-1,1).view(2,4)", "x.reshape(2,4)", "2,1,4")
        self.assertEqual(result.status, "equivalent")

    def test_negative_axes_and_inference(self):
        result = pair(
            "x.permute((0,2,-2)).flatten(-2,-1)", "x.transpose(1,2).contiguous().view(x.size(0),-1)"
        )
        self.assertEqual(result.status, "equivalent")

    def test_insert_remove_and_split_axes_without_copying(self):
        a = "x.swapdims(0,2).unflatten(0, [-1,2]).unsqueeze(-2).squeeze()"
        b = "x.reshape(2,3,2,2).permute(2,3,1,0)"
        self.assertEqual(pair(a, b).status, "equivalent")
        self.assertEqual(pair("x.squeeze(1)").status, "equivalent")
        self.assertEqual(pair("x.squeeze()", spec="1,1").status, "unknown")
        self.assertEqual(pair("x.unsqueeze(-4)", "x.view(1,2,3,4)").status, "equivalent")
        # The axes still cannot be combined by a view after removing a singleton.
        self.assertEqual(pair("x.transpose(0,1).unsqueeze(1).squeeze(1).view(-1)").kind, "validity")

    def test_moving_an_axis_preserves_order_of_the_others(self):
        self.assertEqual(pair("x.moveaxis(-1,0)", "x.permute(2,0,1)").status, "equivalent")
        self.assertEqual(pair("x.movedim(0,-1)", "x.permute(1,2,0)").status, "equivalent")

    def test_no_allocation_for_large_inputs(self):
        r = pair("x.transpose(0,1).reshape(*x.shape)", spec="8192,8192,128")
        self.assertEqual(r.kind, "values")
        self.assertNotEqual(r.witness.left_input, r.witness.right_input)

    def test_timeout_cannot_pass(self):
        with patch("torch_reorder.proof.z3.Optimize") as optimize:
            optimize.return_value.check.return_value = z3.unknown
            optimize.return_value.reason_unknown.return_value = "timeout"
            result = pair("x.transpose(0,1).reshape(*x.shape)")
        self.assertEqual(result.status, "unknown")
        self.assertIn("timeout", result.reason)
        optimize.return_value.model.assert_not_called()


class Specialization(TestCase):
    def test_shape_comparisons_preserve_python_sequence_types(self):
        fn = Program.parse(
            """
from torch import Tensor

def f(x: Tensor) -> Tensor:
    y: Tensor = x
    if len(y.size()) == y.ndim == 2 and y.shape == (2, 3) and y.shape != [2, 3]:
        return y.swapaxes(0, 1)
    return y
""",
            "f",
        )
        self.assertEqual(fn.run((2, 3)).shape, (3, 2))
        self.assertEqual(fn.run((2, 4)).shape, (2, 4))

    def test_integer_arguments_must_be_exact(self):
        source = "def f(x, n): return x.unflatten(0, (n, -1))"
        for n in (True, 2**63):
            with self.assertRaises(Unsupported):
                Program.parse(source, "f", constants={"n": n})

    def test_short_circuit_rebinding_and_early_return(self):
        source = """
import torch as th

def f(x):
    a,b,c = x.size()
    y = x
    if 1 <= a < 4 and not (b % 3):
        x = th.permute(y, [0,2,1])
        if b == 3 or x.sum() > 0:
            return x.transpose(-2,-1)
    return y
"""
        result = compare(Program.parse(source, "f"), expression("x"), "1:4,3,1:4")
        self.assertEqual((result.status, result.examined), ("equivalent", 16))

    def test_star_expansion_and_slice(self):
        r = pair("x.reshape(*x.shape[:2], -1)", "x.reshape(x.shape[::-1]).reshape(2,3,4)")
        self.assertEqual(r.status, "equivalent")

    def test_unresolved_shape_does_not_hide_later_difference(self):
        fn = Program.parse(
            """
def f(x):
    if x.size(0) == 1:
        return x.relu()
    return x.transpose(1,2)
""",
            "f",
        )
        result = compare(fn, expression("x"), "1:2,3,4")
        self.assertEqual((result.kind, result.shape), ("shape", (2, 3, 4)))

    def test_first_unresolved_input_is_reported(self):
        fn = Program.parse(
            """
def f(x):
    if x.shape[0] == 3:
        return x.sum()
    return x
""",
            "f",
        )
        self.assertEqual(compare(fn, fn, "1:2,4").status, "equivalent")
        r = compare(fn, fn, "1:4,4")
        self.assertEqual((r.status, r.shape, r.examined), ("unknown", (3, 4), 4))

    def test_unsupported_constructs_cannot_pass(self):
        for expr in (
            "x.sum()",
            "x[0]",
            "x + x",
            "x.view(True)",
            "x.reshape(1//0)",
            "x.shape[77]",
            "x.unsqueeze_(0)",
            "x.movedim((0,1),(1,0))",
            "x.squeeze((0,1))",
            "x.flatten(out=x)",
            "y",
            "x.shape",
        ):
            with self.subTest(expr=expr):
                self.assertEqual(pair(expr, expr).status, "unknown")

    def test_reject_import_shadowing_and_decorators(self):
        for source in (
            "import torch as x\ndef f(x): return x",
            "@cached\ndef f(x): return x",
            "import torch\ndef f(x):\n    torch = x\n    return torch",
            "def f(x):\n    return x.reshape(len(x.shape),-1)\n    len = 0",
            "import torch as Tensor\nfrom torch import Tensor\ndef f(x): return x",
        ):
            with self.assertRaises(Unsupported):
                Program.parse(source, "f")
