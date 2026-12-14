// Python rounds nearest ties to even. Math.round alone chooses the upper boundary.
export function sampleAt(seconds, rate) {
  const value = seconds * rate;
  const lower = Math.floor(value);
  return value - lower === 0.5 && lower % 2 === 0 ? lower : Math.round(value);
}

export function selection(start, end, project) {
  if (![start, end].every(Number.isFinite) || start < 0 || start >= end || end > project.duration) {
    throw new Error("Choose a start before the end, within this recording.");
  }
  const first = sampleAt(start, project.sample_rate);
  const stop = sampleAt(end, project.sample_rate);
  if (stop <= first) throw new Error("Selection rounds to zero samples. Widen it by at least one sample.");
  return { first, stop, seconds: [first / project.sample_rate, stop / project.sample_rate] };
}

export function describeEvent(project, layerId, editId, { first, stop }, fadeSeconds) {
  if (!Number.isFinite(fadeSeconds) || fadeSeconds < 0) throw new Error("Enter a nonnegative fade.");
  const count = stop - first;
  const requested = sampleAt(fadeSeconds, project.sample_rate);
  const fade = Math.min(requested, Math.floor((count - 1) / 2));
  const overlap = project.edits.some(e =>
    e.layer_id === layerId && e.id !== editId && e.start_sample < stop && e.end_sample > first);
  const samples = n => n === 1 ? "1 sample" : n + " samples";
  const detail = fade ? samples(fade) + " per fade" : "no fade";
  return [
    "Samples [" + first + ", " + stop + ") · " + samples(count) + " · " + detail + ".",
    requested > fade ? "Saving shortens the fade so this event reaches its target." : "",
    overlap ? "Overlapping events on this layer multiply their gains." : "",
  ].filter(Boolean).join(" ");
}
