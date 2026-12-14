import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const { sampleAt, selection, describeEvent } = await import(process.argv[2]);
const vectors = JSON.parse(readFileSync(0, "utf8"));
for (const [t, rate, expected] of vectors) {
  assert.equal(sampleAt(t, rate), expected);
  assert.equal(sampleAt(expected / rate, rate), expected);
}
// These decimal strings straddle a binary64 half after multiplication.
assert.equal(sampleAt(Number("0.0626875"), 8000), 501);
assert.equal(sampleAt(Number("0.06275"), 8000), 502);
assert.equal(sampleAt(Number("0.085"), 44100), 3749);
const project = { sample_rate: 8000, duration: 1, edits: [
  { id: "old", layer_id: "s", start_sample: 0, end_sample: 10 }
] };
const span = selection(.0000625, .0003125, project);
assert.deepEqual(span, { first: 0, stop: 2, seconds: [0, .00025] });
assert.throws(() => selection(0, .0000625, project), /zero samples/);
assert.throws(() => selection(NaN, .25, project), /start before/);
const revision = describeEvent(project, "s", "old", span, .005);
assert.match(revision, /no fade/);
assert.doesNotMatch(revision, /multiply/);
assert.match(describeEvent(project, "s", null, span, 0), /multiply/);
assert.doesNotMatch(describeEvent(project, "other", null, span, 0), /multiply/);
const adjacent = selection(10 / 8000, 20 / 8000, project);
assert.doesNotMatch(describeEvent(project, "s", null, adjacent, 0), /multiply/);
console.log("Checked", vectors.length, "precision cases, selections and overlapping events");
