"""Installed, model-free browser journey. Run separately with Chrome and Playwright."""
from io import BytesIO
from pathlib import Path
import tempfile
from threading import Thread

import numpy as np
from playwright.sync_api import expect, sync_playwright
import soundfile as sf

from stemscene import Project
from stemscene.server import BrowserSession, make_server


def check(browser, root, width):
    session = BrowserSession(root / "workspace")
    samples = np.full((44100, 1), .25)
    sf.write(root / "tone.wav", samples, 44100, subtype="DOUBLE")
    project = Project.create(root / "tone.wav", session.workspace / "projects" / ("a" * 32))
    layer = project.add_estimates({"supplied fixture": samples})["supplied fixture"]
    project.edit(layer, .12, .25, .337)
    project_path = project.root

    with make_server(session, 0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        page = browser.new_page(viewport={"width": width, "height": 900}, reduced_motion="reduce")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            start = page.locator("#start-time")
            stop = page.locator("#end-time")
            gain = page.locator("#gain-value")
            plan = page.locator("#edit-plan")
            apply = page.locator("#apply-edit")
            expect(plan).to_contain_text("220 samples per fade")
            expect(gain).to_have_value("0.337")
            assert page.locator("#edit-form").evaluate("form => form.checkValidity()")
            start.fill("0.11")
            apply.press("Enter")
            expect(page.locator("#status-message")).to_contain_text("Level change saved")
            units = page.locator("#time-unit")
            units.select_option("samples")
            expect(start).to_have_value("4851")
            expect(stop).to_have_value("11025")
            expect(page.locator("#fade-time")).to_have_value("220")
            units.select_option("seconds")
            event, = Project.load(project_path).edits
            assert (event["start_sample"], event["gain"], event["fade_samples"]) == (4851, .337, 220)

            # Exercise an existing project, then compare the audition WAV and saved interval.
            page.locator("#bundle-input").set_input_files(
                Path(__file__).parents[1] / "docs/demo/assets/model-free-editing.zip")
            expect(gain).to_have_value("0.25")
            page.locator(".event-select").press("Enter")
            expect(start).to_be_focused()
            assert start.evaluate("el => getComputedStyle(el).outlineStyle !== 'none'")
            stop.fill("0.10001")
            units.select_option("samples")
            expect(units).to_have_value("seconds")
            expect(stop).to_have_value("0.10001")
            expect(plan).to_contain_text("zero samples")
            apply.press("Enter")
            expect(page.locator("#error-message")).to_contain_text("zero samples")
            page.locator("#dismiss-error").click()
            stop.fill("0.100125")
            units.select_option("samples")
            expect(start).to_have_value("800")
            expect(stop).to_have_value("801")
            with page.expect_response(lambda r: "/api/audio?" in r.url) as one:
                page.locator("#listen-original-span").click()
            assert "start_sample=800&end_sample=801" in one.value.url
            with page.expect_response(lambda r: r.url.endswith("/api/edit")) as corrected:
                apply.press("Enter")
            change, = corrected.value.json()["edits"]
            assert (change["start_sample"], change["end_sample"]) == (800, 801)
            page.locator("#undo-button").click()
            expect(stop).to_have_value("2400")
            units.select_option("seconds")
            start.fill("0.0000625")
            stop.fill("0.0003125")
            gain.fill("0")
            expect(plan).to_contain_text("Samples [0, 2)")
            expect(plan).to_contain_text("shortens the fade")
            with page.expect_response(lambda r: "/api/audio?" in r.url) as audition:
                page.locator("#listen-original-span").click()
            assert "start_sample=0&end_sample=2" in audition.value.url
            audio, rate = sf.read(BytesIO(audition.value.body()), always_2d=True)
            assert rate == 8000 and audio.shape == (2, 2)
            with page.expect_response(lambda r: r.url.endswith("/api/edit")) as saved:
                apply.press("Enter")
            event, = saved.value.json()["edits"]
            assert [event[k] for k in ("start_sample", "end_sample", "fade_samples", "gain")] == [0, 2, 0, 0]
            page.locator("#undo-button").click()
            expect(start).to_have_value("0.1")
            expect(stop).to_have_value("0.3")
            expect(gain).to_have_value("0.25")
            expect(plan).to_contain_text("Samples [800, 2400)")
            units.select_option("samples")
            page.locator("#new-event").press("Enter")
            expect(start).to_be_focused()
            expect(plan).to_contain_text("multiply")
            with page.expect_response(lambda r: r.url.endswith("/api/edit")) as addition:
                apply.press("Enter")
            original, twin = addition.value.json()["edits"]
            labels = page.locator(".event-select")
            expect(labels).to_have_count(2)
            for selector in (".event-select", ".event-remove"):
                names = page.locator(selector).evaluate_all("nodes => nodes.map(n => n.getAttribute('aria-label'))")
                assert len(set(names)) == 2
            page.locator(".edit-ids summary").click()
            expect(page.locator("#event-id")).to_have_value(twin["id"])
            labels.last.press("Enter")
            expect(page.locator("#event-id")).to_have_value(original["id"])
            expect(page.locator("#layer-id")).to_have_value(original["layer_id"])
            page.locator("#event-id").focus()
            assert page.locator("#event-id").evaluate("el => el.selectionEnd - el.selectionStart === 32")
            page.locator("#new-event").click()
            expect(page.locator("#event-id")).to_be_hidden()
            stop.fill("2805")
            start.fill("2803")
            expect(plan).to_contain_text("2 samples · no fade")
            expect(plan).not_to_contain_text("multiply")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            assert not errors, errors
            print(f"Reopened, edited and undid exact sample spans at {width}px")
        finally:
            page.close()
            server.shutdown()
            thread.join(timeout=5)


if __name__ == "__main__":
    with sync_playwright() as playwright:
        chrome = playwright.chromium.launch(channel="chrome")
        try:
            for viewport in (375, 1280):
                with tempfile.TemporaryDirectory() as folder:
                    check(chrome, Path(folder), viewport)
        finally:
            chrome.close()
