"""Complete, non-overlapping audio windows shared by temporal evaluators."""

import math


def window_ranges(samples, sample_rate, *, seconds=10, minimum_tail_seconds=1):
    """Keep a short final window; merge a sub-minimum tail into its predecessor."""
    if type(samples) is not int or samples <= 0 or type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("Positive integer audio length and sample rate required")
    if not (
        math.isfinite(seconds)
        and math.isfinite(minimum_tail_seconds)
        and 0 < minimum_tail_seconds <= seconds
    ):
        raise ValueError("Require 0 < minimum tail <= window duration")
    width = round(seconds * sample_rate)
    minimum = round(minimum_tail_seconds * sample_rate)
    if minimum < 1 or width < minimum:
        raise ValueError("Window durations must represent positive sample counts")
    ranges = [(start, min(start + width, samples)) for start in range(0, samples, width)]
    if len(ranges) > 1 and ranges[-1][1] - ranges[-1][0] < minimum:
        ranges[-2:] = [(ranges[-2][0], samples)]
    return ranges


def reduce_windows(windows, samples):
    """Validate complete coverage and compute the duration-weighted scalar."""
    if not windows or type(samples) is not int or samples <= 0:
        raise ValueError("Nonempty window scores and positive audio length required")
    end, weighted = 0, 0.0
    for window in windows:
        if set(window) != {"start_sample", "end_sample", "score"}:
            raise ValueError("Window requires sample boundaries and score")
        start, stop, score = (window[k] for k in ("start_sample", "end_sample", "score"))
        if (
            type(start) is not int
            or type(stop) is not int
            or start != end
            or not start < stop <= samples
        ):
            raise ValueError("Window scores must cover audio once in temporal order")
        if type(score) not in (int, float) or not math.isfinite(score):
            raise ValueError("Finite window score required")
        weighted += (stop - start) * score
        end = stop
    if end != samples:
        raise ValueError("Window scores omit the end of the audio")
    return weighted / samples


WINDOW_DEFINITION = {
    "window_seconds": 10,
    "stride_seconds": 10,
    "tail": "keep; merge into previous when shorter than 1 second",
    "short_audio": "one complete window",
    "within_sample": "duration_weighted_mean",
    "across_trials": "arithmetic_mean",
}
