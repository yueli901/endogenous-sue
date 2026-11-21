"""The scale exhibit's data convention and its record, on networks small enough for the suite."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
from helpers import require_networks, transit_network

from endogenous_sue import corpus
from endogenous_sue.config import EXHIBIT_CELLS, SCALE_CELLS, TAU_EXHIBITS, ZERO_COST_THROUGH_LINK_COST


def test_the_convention_reaches_only_zero_cost_links_between_through_nodes():
    # Links 1 to 5 of the transit network join zones 1 to 3 and through nodes 4 and 5. Zero the cost of
    # the through link 4 -> 5 and of the connector 1 -> 2, and only the first may change.
    net, _ = transit_network()
    net = dict(net, fft=np.array([0.0, 2.0, 3.0, 0.0, 3.0]))
    assert corpus.zero_cost_through_links(net).tolist() == [False, False, False, True, False]

    with mock.patch.object(corpus, "load", lambda name: (net, np.zeros((3, 3)))):
        changed, _ = corpus.load_with_through_cost("any")
    assert changed["fft"].tolist() == [0.0, 2.0, 3.0, ZERO_COST_THROUGH_LINK_COST, 3.0]
    assert net["fft"][3] == 0.0, "the network as read was changed in place"


def test_the_scale_cell_is_declared_over_sharpness_and_resolved_on_the_convention_instance():
    assert EXHIBIT_CELLS["scale"] == SCALE_CELLS and "scale" in TAU_EXHIBITS
    from reproduction.exhibits.records import Exhibit

    calls = []

    def loader(name):
        calls.append(name)
        return corpus.load_with_through_cost(name)

    require_networks()
    exhibit = Exhibit("scale", "test", loader=loader)
    exhibit.sharpness("Braess-Example")
    assert calls == ["Braess-Example"], "the sharpness scale was not read through the exhibit's loader"


def test_the_exhibit_writes_one_record_with_both_arms_against_the_anchor():
    require_networks()
    import reproduction.exhibits.records as records
    import reproduction.exhibits.scale as scale

    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        sink = scratch / "scale" / "Braess-Example_tau200.jsonl"
        with mock.patch.dict(records.EXHIBIT_CELLS, {"scale": (("Braess-Example", 200.0),)}), \
                mock.patch.object(scale, "FLOWS", scratch / "flows"):
            status = scale.main(["--networks", "Braess-Example", "--dispersions", "200",
                                 "--out", str(sink), "--checkpoint-dir", str(scratch / "ckpt")])
        assert status == 0
        rows = [json.loads(line) for line in sink.read_text().splitlines() if line.strip()]
        assert len(rows) == 1
        row = rows[0]
        assert row["tau"] == 200.0 and abs(row["mu"] * row["cbar"] - 200.0) < 1e-9
        for arm in ("fixed", "practical"):
            assert row[f"{arm}_conserves"], f"{arm} lost demand on a network that has no reason to"
            assert row[f"{arm}_gap_to_ue"] >= -1e-12
            assert (scratch / "flows" / row[f"{arm}_flow_file"]).is_file()
        assert row["ue_converged"] and row["ue_relative_gap"] <= 1e-6
        assert row["zero_cost_through_links"] == 0
        cached = scratch / "ue" / "Braess-Example.npz"
        assert cached.is_file(), "the anchor was not cached beside the sink"
