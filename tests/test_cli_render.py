import json

from relay_rhythm.cli import main


def test_render_cli_writes_stems_and_timeline(tmp_path):
    rc = main(["render", "--fixture", "steady_120", "--out", str(tmp_path), "--no-notes",
               "--command", "14:drums quieter"])
    assert rc == 0
    for f in ("dry.wav", "bass.wav", "drums.wav", "mix.wav", "timeline.json"):
        assert (tmp_path / f).stat().st_size > 1000
    t = json.loads((tmp_path / "timeline.json").read_text())
    assert t["meta"]["synthetic"] and t["meta"]["clipped_samples"] == 0
    assert t["commands"][0]["final"] == "applied"
    assert t["applied"][0]["applied_sample"] == t["applied"][0]["committed_target_sample"]
