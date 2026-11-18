"""A directly entered face is grown until its own cost refuses nothing outside it."""
from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
from helpers import require_networks, transit_network

import reproduction.exhibits.certificate_sweep as sweep
from endogenous_sue.config import DEFAULTS
from endogenous_sue.network import NetworkArrays


def _scripted(arrays, refusals):
    """A ladder that certifies whatever face it is given, and a cost that refuses what the script says.

    The loop under test decides only which pairs join the face and when to stop, so the solve and the
    admissibility rule are replaced by a record of how they were called.
    """
    calls = []
    answers = iter(refusals)

    def direct(net, od, mu, x0, pairs, masks, settings, progress=None, deadline=None,
               checkpoint=None):
        calls.append(dict(pairs=list(pairs), masks={d: mask.copy() for d, mask in masks.items()},
                          checkpoint=checkpoint))
        return np.zeros(arrays.n_links), dict(certified_face=True, vertex_mixture=[], phase="ladder")

    patches = (mock.patch.object(sweep, "direct_face", direct),
               mock.patch.object(sweep, "rebuild_mixture", lambda *args: []),
               mock.patch.object(sweep, "violating_pairs", lambda *args, **kwargs: next(answers)))
    return calls, patches


def _run(refusals, checkpoint=None):
    net, od = transit_network()
    arrays = NetworkArrays.from_dict(net)
    base = {2: np.array([False, False, True, True, True])}
    calls, patches = _scripted(arrays, refusals)
    with patches[0], patches[1], patches[2]:
        x, record, pairs, masks = sweep.closed_direct_face(
            net, od, 1.0, np.zeros(arrays.n_links), [(2, 1)], base, DEFAULTS, arrays,
            arrays.topology(), checkpoint=checkpoint)
    return calls, record, pairs, masks, base


def test_refused_pairs_join_the_face_and_leave_the_base_until_none_is_refused():
    # Round one refuses a base link and a link the base omits. Round two refuses the first again, which
    # is already in the face, and one more base link. Round three refuses nothing.
    calls, record, pairs, masks, base = _run(
        [[(2, 3, -1e-3), (2, 0, 2e-3)], [(2, 3, -1e-3), (2, 4, -5e-4)], []],
        checkpoint=Path("cell.npz"))
    assert [call["pairs"] for call in calls] == [
        [(2, 1)], [(2, 0), (2, 1), (2, 3)], [(2, 0), (2, 1), (2, 3), (2, 4)]]
    # A pair in the face is weighed by the face, so it cannot also sit in the base.
    assert calls[0]["masks"][2].tolist() == [False, False, True, True, True]
    assert calls[1]["masks"][2].tolist() == [False, False, True, False, True]
    assert calls[2]["masks"][2].tolist() == [False, False, True, False, False]
    assert base[2].tolist() == [False, False, True, True, True], "the caller's base was edited"
    assert record["closure_added_pairs"] == [[2, 0], [2, 3], [2, 4]]
    assert record["inadmissible_pairs"] == []
    assert pairs == [(2, 0), (2, 1), (2, 3), (2, 4)] and masks[2].tolist() == calls[2]["masks"][2].tolist()
    # The first entry is the call this route always made. Each regrown face has its own state file.
    names = [call["checkpoint"] for call in calls]
    assert names[0] == Path("cell.npz") and len(set(names)) == 3


def test_a_face_admissible_at_once_is_entered_once_and_nothing_is_added():
    calls, record, pairs, masks, base = _run([[]])
    assert len(calls) == 1 and pairs == [(2, 1)]
    assert record["closure_added_pairs"] == [] and record["inadmissible_pairs"] == []
    assert masks[2].tolist() == base[2].tolist()


def test_a_refusal_inside_the_face_is_reported_and_not_looped_on():
    # The cost refuses a pair the face already holds. Growing cannot repair that, so the loop stops
    # and the record carries the pair, which keeps the row from being called admissible.
    calls, record, pairs, _, _ = _run([[(2, 1, 3e-4)]])
    assert len(calls) == 1 and pairs == [(2, 1)]
    assert record["inadmissible_pairs"] == [[2, 1, 3e-4]]


def test_on_a_real_face_that_is_admissible_the_route_returns_what_it_always_returned():
    require_networks()
    from endogenous_sue import corpus
    from endogenous_sue.certificate import certify
    from endogenous_sue.equilibrium import solve_inclusion
    from endogenous_sue.tied import contested_pairs

    net, od = corpus.load("Berlin-Prenzlauerberg-Center")
    arrays = NetworkArrays.from_dict(net)
    inclusion = solve_inclusion(net, od, 1.0, DEFAULTS)
    contested, base_masks = contested_pairs(inclusion.masks())
    before_x, before = sweep.direct_face(net, od, 1.0, inclusion.x, contested, base_masks, DEFAULTS)
    x, record, pairs, masks = sweep.closed_direct_face(
        net, od, 1.0, inclusion.x, contested, base_masks, DEFAULTS, arrays, arrays.topology())
    assert record["closure_added_pairs"] == [] and record["inadmissible_pairs"] == []
    np.testing.assert_array_equal(x, before_x)
    assert record["vertex_mixture"] == before["vertex_mixture"]
    assert pairs == sorted({(int(d), int(link)) for d, link in contested})
    potential = sweep.potentials(arrays.topology(), arrays.cost(np.maximum(x, 0.0)))
    mixture = sweep.rebuild_mixture(arrays, arrays.topology(), od, potential, record, masks)
    certificate = certify(net, od, 1.0, np.maximum(x, 0.0), mixture, DEFAULTS)
    assert certificate.certified, f"{certificate.kind}: {certificate.reason}"


def test_the_exhibit_never_hands_a_ladder_the_complete_rung():
    """Every face the exhibit solves is solved with the complete rung switched off.

    Read from the source and not from a run, because the property is about every call site, including
    routes that no network small enough for the suite reaches. A new call that forgets the switch fails
    here instead of on a cluster wall twelve hours later.
    """
    import ast
    import inspect

    tree = ast.parse(Path(sweep.__file__).read_text())
    found: dict = {"solve_face_admissible": [], "direct_face": [], "solve_face_ladder": []}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in found:
            given = {keyword.arg: keyword.value for keyword in node.keywords}
            found[node.func.id].append((node.lineno, given.get("use_complete")))

    assert found["solve_face_admissible"], "the exhibit solves no face here, so nothing is tested"
    for line, value in found["solve_face_admissible"]:
        assert isinstance(value, ast.Constant) and value.value is False, (
            f"certificate_sweep.py:{line} solves a face without use_complete=False")
    for name in ("direct_face", "solve_face_ladder"):
        for line, value in found[name]:
            assert value is None or (isinstance(value, ast.Name) and value.id == "use_complete") or (
                isinstance(value, ast.Constant) and value.value is False), (
                f"certificate_sweep.py:{line} hands {name} the complete rung")
    assert inspect.signature(sweep.direct_face).parameters["use_complete"].default is False
