"""Sample-level editing contracts on the shipped synthetic project and known signals."""
import json
import math
from pathlib import Path
import shutil
import subprocess
import zipfile

import numpy as np
import pytest
import soundfile as sf

import stemscene
from stemscene import Project, export_project, reopen_export, replay_export
from stemscene.audio import AudioContractError


BUNDLE = Path(__file__).parents[1] / "docs/demo/assets/model-free-editing.zip"


def test_short_mute_hits_target_and_changes_only_the_selected_channel_samples(tmp_path):
    with zipfile.ZipFile(BUNDLE) as archive:
        archive.extractall(tmp_path / "bundle")
    project = reopen_export(tmp_path / "bundle", tmp_path / "session")
    original = project.render()
    layer, = project.layers
    start = 2803  # outside the saved example event
    for length in (1, 2, 3, 4, 5, 6, 7, 8, 10, 16, 32, 40, 64, 80, 81, 160, 400):
        stop = start + length
        identifier = project.edit(layer.id, start / 8000, stop / 8000, 0)
        saved = project.edits[-1]
        assert saved["fade_samples"] == min(40, (length - 1) // 2)
        assert project.envelope(layer.id)[start:stop].min() == 0
        mixed = project.render()
        assert np.array_equal(mixed[:start], original[:start])
        assert np.array_equal(mixed[stop:], original[stop:])
        if length == 2:
            assert np.count_nonzero(mixed != original) == 4
            assert np.array_equal(mixed[start:stop], original[start:stop] - layer.samples[start:stop])
            export_project(project, tmp_path / "exchange")
            assert np.array_equal(replay_export(tmp_path / "exchange"), mixed)
            recipient = reopen_export(tmp_path / "exchange", tmp_path / "recipient")
            assert recipient.edits[-1]["id"] == identifier
            assert recipient.undo() and np.array_equal(recipient.render(), original)
        assert project.undo()


def test_historical_ramps_replay_until_replaced_and_undo_restores_exact_definition(tmp_path):
    signal = np.full((44100, 1), .25)
    sf.write(tmp_path / "source.wav", signal, 44100, subtype="DOUBLE")
    project = Project.create(tmp_path / "source.wav", tmp_path / "session")
    layer = project.add_estimates({"fixture": signal})["fixture"]
    event = project.edit(layer, 0, 2 / 44100, 0)
    path = project.root / "project.json"
    document = json.loads(path.read_text())
    document["edits"][0]["fade_samples"] = 1  # prior two-sample event, both edges unity
    path.write_text(json.dumps(document))
    project = Project.load(project.root)
    assert np.array_equal(project.render(), signal)
    assert project.edit(layer, 0, 2 / 44100, 0, edit_id=event) == event
    assert np.array_equal(project.render()[:2], np.zeros((2, 1)))
    assert project.undo() and project.edits == document["edits"]
    assert np.array_equal(project.render(), signal)
    project.edit(layer, .12, .25, .337, edit_id=event)
    saved, = project.edits
    assert saved["fade_samples"] == 220
    assert saved["gain"] == .337
    project.edit(layer, .16, .18, .2, fade_seconds=0)
    assert project.envelope(layer)[7500] == .337 * .2
    before = path.read_bytes()
    with pytest.raises(AudioContractError, match="zero samples"):
        project.edit(layer, 0, .1 / 44100, 0)
    assert path.read_bytes() == before


@pytest.mark.skipif(not shutil.which("node"), reason="Node only needed for browser/Python parity")
def test_browser_and_python_agree_at_and_around_sample_ties():
    module = Path(stemscene.__file__).parent / "web/event.mjs"
    vectors = [(t, rate, round(t * rate))
               for rate in (8000, 44100, 48000, 96000, 192000)
               for index in (0, 1, 2, 3, 220, 2803, rate * 600 - 1)
               for mid in [(index + .5) / rate]
               for t in (math.nextafter(mid, 0), mid, math.nextafter(mid, math.inf))]
    script = Path(__file__).with_name("editor_boundaries.mjs")
    subprocess.run(["node", script, module.as_uri()], input=json.dumps(vectors), text=True,
                   check=True, timeout=20)

@pytest.mark.parametrize("rate,start,end,first,stop", [
    (8000, 0.0626875, 0.06275, 501, 502),
    (44100, 0.085, 0.1, 3749, 4410),
    (8000, 0.0000625, 0.0003125, 0, 2),
])
def test_binary64_seconds_round_the_computed_product(tmp_path, rate, start, end, first, stop):
    values = np.full((rate, 1), .25)
    sf.write(tmp_path / "signal.wav", values, rate, subtype="DOUBLE")
    project = Project.create(tmp_path / "signal.wav", tmp_path / "session")
    layer = project.add_estimates({"fixture": values})["fixture"]
    project.edit(layer, start, end, 0, fade_seconds=0)
    event, = project.edits
    assert (event["start_sample"], event["end_sample"]) == (first, stop)
    assert np.flatnonzero(project.envelope(layer) == 0).tolist() == list(range(first, stop))
