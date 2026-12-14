# Audio contract

- Import admits bounded WAV/FLAC lossless media, preserving a byte-for-byte source copy and SHA-256. Project arrays use `(samples, channels)` float64. Source sample count, declared rate and channels remain authoritative.
- The learned engine currently accepts mono. The project/edit/export core supports mono and stereo arrays, but this is not a claim of stereo source separation.
- AudioSep and learned refinement operate at 32 kHz. SciPy polyphase FIR resampling uses a Kaiser window with beta 5, compensated linear-phase group delay, constant edge padding and explicit right trimming/padding to the original length. There is no fitted delay from clean references and no loudness normalization. Bandwidth lost by model-rate resampling cannot be restored by upsampling.
- AudioSep uses five-second windows with two-second overlap and positive Hann overlap-add weights. The refiner uses a centered periodic-Hann STFT; its short and bounded long-context policies are described in `refinement-method.md`. This is offline processing, not causal live streaming.
- Stable layer IDs persist across edits and revised estimates. Exact duplicate descriptions group. Locked arrays remain byte-for-byte unchanged when adding requests. Highly overlapping new requests against a lock produce an explicit conflict rather than silent reassignment. Anchors refer only to time spans in the mixed recording; model similarity is not proof of isolation.
- Every project has `residual = original - sum(stems)`. This algebraic identity is independently checked in actual exported WAVs. It says nothing by itself about correct attribution.
- An edit applies `original + sum((gain_envelope - 1) * estimated_stem)`. Fades occur inside the selected half-open sample span. Samples outside all edits are not arithmetically changed in the decoded render. Saved event IDs allow gain/span replacement without stacking another operation; separate events deliberately multiply where they overlap. Removing an event is undoable. Persisted undo restores the preceding state, including gains and identities.
- Default exports use DOUBLE (float64) WAV. FLOAT (float32) is available with explicit quantization. Actual WAV round trips must meet fixed maximum absolute amplitude errors: DOUBLE `1e-12`, FLOAT `1e-6`, for unity reconstruction, edited replay, saved mix and decoded original. Incompatible extreme cancellation or precision is rejected before publication. The manifest records measured errors and tolerance.
- Mix peak policy is explicit: reject above unity by default, preserve out-of-range floating samples when chosen, or hard clip only the final mix when chosen. Hard clipping is rejected if it would change any unedited original sample. Stems are never secretly normalized. Browser audition uses FLOAT WAV and the browser/device playback path; listening is not a bit-exact export verification.
- Defaults bound the source to 256 MiB, duration to 600 seconds, decoded arrays to 512 MiB, project arrays to 2 GiB, learned queries to eight, and inference chunks to at most ten seconds. CPU/MPS latency and memory vary with the recording and shared machine. Cancellation is checked between bounded model chunks; it is not an immediate interruption of a running kernel.

The manifest and WAV envelopes are sufficient to replay an edit without model weights. The original source bytes are included in exports. The separate clean-reference evaluator is not needed for replay.

## Sample boundaries and short fades

A sample index counts one instant across all channels. The editor and CLI
use the half-open interval `[start_sample, end_sample)`. The CLI, Python API
and editor use [binary64 floating point](https://docs.python.org/3/tutorial/floatingpoint.html)
for seconds. They multiply the parsed seconds by the sample rate in
binary64, then round the product to the nearest sample. Half ties in that product
follow [Python's even choice](https://docs.python.org/3/library/functions.html#round).
The browser implements that rule explicitly because [Math.round](https://tc39.es/ecma262/multipage/numbers-and-dates.html#sec-math.round)
chooses the upper boundary at a positive tie. A selection rounding to zero
samples cannot be auditioned or saved. Increase the end by one sample.

A typed decimal half-sample can fall to either side of a tie after
conversion. At 8 kHz, `0.0626875` seconds produces
`501.49999999999994`. With end `0.06275` the saved interval is
`[501, 502)`. At 44.1 kHz, `0.085` seconds produces
`3748.5000000000005` and selects sample 3749. These are the same rules
for start, end and requested fade. For an exact boundary, enter an integer
in **Time entry → Samples** or use `--start-sample`, `--end-sample` and
`--fade-samples`. Check the applied interval in the inspector or CLI receipt.

For a **new or replaced** event spanning `N` samples, the applied fade at
each edge is `min(requested, floor((N - 1) / 2))` samples. Each ramp starts
from unity at its outer edge and excludes the target endpoint. The remaining
center always includes at least one sample at the chosen gain. A zero fade
changes the whole interval, which can introduce a discontinuity. Longer
fades can help with audible clicks. Separate overlapping events multiply
these gains on the same layer.

| Span at 8 kHz | Applied samples per edge at the default 5 ms | Samples at the target |
| ---: | ---: | ---: |
| 2 | 0 | 2 |
| 3 | 1 | 1 |
| 80 | 39 | 2 |
| 81 | 40 | 1 |
| 160 | 40 | 80 |

Earlier events can spend their entire span on ramps. Their stored counts
continue to replay exactly, including after reopening an export or undoing
a replacement. Updating such an event applies the new cap.

The [Audacity selection toolbar](https://manual.audacityteam.org/man/selection_toolbar.html)
is a useful precedent for direct numeric entry, and its
[adjustable fade](https://manual.audacityteam.org/man/adjustable_fade.html)
makes endpoints explicit. Here the inspector reports the applied interval
and both edge lengths. The exact gain field survives a round trip through
the editor even when the value falls between [HTML range steps](https://html.spec.whatwg.org/multipage/input.html#range-state-(type=range)).
