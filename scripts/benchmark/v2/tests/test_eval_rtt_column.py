"""`eval_rtt_column` — fit on one RTT column, evaluate on another.

The latency-troubleshooting profile fits every LTD on the mesh's p5 RTT
(`rtt_ms`) and scores the troubleshooting pairs on their p95 RTT
(`eval_rtt_ms`). These tests pin the contract both sources share:

* fit samples always read `rtt_ms`, whatever `eval_rtt_column` says;
* eval observations read the named column, and only when it is named;
* a scored pair without a usable eval RTT is a hard error, an unscored one
  is not (the troubleshooting subset need not carry p95 for every mesh pair);
* the materialize manifest records the column.
"""

from __future__ import annotations

import json
import tempfile
import textwrap
import unittest
from pathlib import Path

from scripts.benchmark.v2.inputs import materialize_inputs
from scripts.benchmark.v2.sources.generic_csv import GenericCSVSource
from scripts.benchmark.v2.sources.traffic_weighted_csv import TrafficWeightedCSVSource

# rtt_ms is the fit statistic (p5), eval_rtt_ms the eval one (p95): every eval
# RTT is the fit RTT + 100, so the two are told apart at a glance. t3's pair
# from 2.2.2.2 has no p95, and is never in the troubleshooting subset below.
_MESH_CSV = textwrap.dedent("""
    vp_id,vp_lat,vp_lon,target_id,target_lat,target_lon,rtt_ms,eval_rtt_ms
    1.1.1.1,33.0,-84.0,t1,40.0,-100.0,10.0,110.0
    2.2.2.2,47.0,-122.0,t1,40.0,-100.0,11.0,111.0
    1.1.1.1,33.0,-84.0,t2,41.0,-101.0,12.0,112.0
    2.2.2.2,47.0,-122.0,t2,41.0,-101.0,13.0,113.0
    1.1.1.1,33.0,-84.0,t3,42.0,-102.0,14.0,114.0
    2.2.2.2,47.0,-122.0,t3,42.0,-102.0,15.0,
""").strip() + "\n"

# The troubleshooting pairs: the flows of the VP that observes higher latency.
_SUBSET_CSV = textwrap.dedent("""
    vp_id,target_id
    1.1.1.1,t1
    1.1.1.1,t2
    1.1.1.1,t3
""").strip() + "\n"


class _TmpFiles(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.mesh = root / "mesh.csv"
        self.mesh.write_text(_MESH_CSV)
        self.subset = root / "troubleshooting_pairs.csv"
        self.subset.write_text(_SUBSET_CSV)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    @staticmethod
    def _rtts(source) -> dict[tuple[str, str], float]:
        return {
            (str(vp), t.target_id): float(rtt)
            for t in source.iter_eval_targets()
            for vp, _, rtt in t.obs
        }


class TestGenericCSVEvalRttColumn(_TmpFiles):
    def _make(self, **kwargs) -> GenericCSVSource:
        # t3 has an empty p95, so the plain-mesh tests evaluate t1/t2 only.
        return GenericCSVSource(
            slice="head2", setup="anchors_to_probes", csv_path=self.mesh, **kwargs,
        )

    def test_default_evaluates_on_rtt_ms(self) -> None:
        """A mesh that carries the column evaluates as before unless asked."""
        rtts = self._rtts(self._make())
        self.assertEqual(rtts[("1.1.1.1", "t1")], 10.0)
        self.assertEqual(rtts[("2.2.2.2", "t2")], 13.0)

    def test_eval_reads_the_named_column(self) -> None:
        rtts = self._rtts(self._make(eval_rtt_column="eval_rtt_ms"))
        self.assertEqual(
            rtts,
            {("1.1.1.1", "t1"): 110.0, ("2.2.2.2", "t1"): 111.0,
             ("1.1.1.1", "t2"): 112.0, ("2.2.2.2", "t2"): 113.0},
        )

    def test_fit_always_reads_rtt_ms(self) -> None:
        fit = list(self._make(eval_rtt_column="eval_rtt_ms").iter_fit_samples())
        self.assertEqual(fit, list(self._make().iter_fit_samples()))
        self.assertTrue(all(float(s.latency) < 100 for s in fit))

    def test_column_name_is_case_insensitive(self) -> None:
        rtts = self._rtts(self._make(eval_rtt_column="EVAL_RTT_MS"))
        self.assertEqual(rtts[("1.1.1.1", "t1")], 110.0)

    def test_missing_column_raises_on_load(self) -> None:
        with self.assertRaisesRegex(ValueError, "no eval RTT column 'p95_ms'"):
            list(self._make(eval_rtt_column="p95_ms").iter_eval_targets())

    def test_non_identifier_name_raises_at_construction(self) -> None:
        with self.assertRaisesRegex(ValueError, "identifier-safe"):
            self._make(eval_rtt_column="p95 ms")

    def test_scored_pair_without_eval_rtt_raises(self) -> None:
        """slice=all scores t3's 2.2.2.2 pair, whose p95 cell is empty."""
        src = GenericCSVSource(
            slice="all", setup="anchors_to_probes", csv_path=self.mesh,
            eval_rtt_column="eval_rtt_ms",
        )
        with self.assertRaisesRegex(ValueError, "target_id=t3"):
            list(src.iter_eval_targets())

    def test_manifest_records_the_column(self) -> None:
        out = materialize_inputs(
            self._make(eval_rtt_column="eval_rtt_ms"),
            run_id="eval-rtt-test", root=Path(self.tmp.name) / "inputs",
        )
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertEqual(manifest["eval_rtt_column"], "eval_rtt_ms")

    def test_manifest_omits_the_column_by_default(self) -> None:
        out = materialize_inputs(
            self._make(), run_id="eval-rtt-test", root=Path(self.tmp.name) / "inputs",
        )
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertNotIn("eval_rtt_column", manifest)


class TestTroubleshootingProfile(_TmpFiles):
    """traffic_weighted_csv's precomputed subset + eval_rtt_column: the subset
    names the scored pairs, the column gives them their inflated RTT."""

    def _make(self, slice: str = "all", **kwargs) -> TrafficWeightedCSVSource:
        return TrafficWeightedCSVSource(
            slice=slice, setup="anchors_to_probes",
            mesh_csv_path=self.mesh, weighted_csv_path=self.subset, k=3,
            eval_rtt_column="eval_rtt_ms", **kwargs,
        )

    def test_scores_only_the_subset_on_its_eval_rtt(self) -> None:
        """t3's empty p95 sits on an unscored pair, so it never raises."""
        self.assertEqual(
            self._rtts(self._make()),
            {("1.1.1.1", "t1"): 110.0, ("1.1.1.1", "t2"): 112.0,
             ("1.1.1.1", "t3"): 114.0},
        )

    def test_fit_matches_the_plain_mesh(self) -> None:
        for fold in ("fold_0", "fold_1", "fold_2"):
            plain = GenericCSVSource(
                slice=fold, setup="anchors_to_probes", csv_path=self.mesh, k=3,
            )
            self.assertEqual(
                list(self._make(slice=fold).iter_fit_samples()),
                list(plain.iter_fit_samples()),
            )

    def test_folds_cover_every_subset_target_once(self) -> None:
        seen = [
            t.target_id
            for fold in ("fold_0", "fold_1", "fold_2")
            for t in self._make(slice=fold).iter_eval_targets()
        ]
        self.assertEqual(sorted(seen), ["t1", "t2", "t3"])


if __name__ == "__main__":
    unittest.main()
