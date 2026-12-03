"""
When to show a thought probe.

Probes come after a random amount of *reading* time (time on probe screens,
questions and pauses does not count), up to a maximum per session. They are
held back for a few seconds after a page turn or a self-report, so they do not
land at moments that are unrepresentative of reading.
"""
import random


class ProbeScheduler:
    def __init__(self, cfg, rng=None):
        self.cfg = cfg
        self.rng = rng or random.Random()
        self.fired = 0
        self.reading_since_last = 0.0
        self.gap = self._draw_gap()

    def _draw_gap(self):
        return self.rng.uniform(self.cfg.probe_min_gap_s, self.cfg.probe_max_gap_s)

    def tick(self, dt):
        """Call every frame while the participant is reading."""
        self.reading_since_last += dt

    def due(self, time_on_page, time_since_self_report):
        c = self.cfg
        return (self.fired < c.probes_per_session
                and self.reading_since_last >= self.gap
                and time_on_page >= c.probe_page_grace_s
                and time_since_self_report >= c.probe_self_report_grace_s)

    def mark_fired(self):
        self.fired += 1
        self.reading_since_last = 0.0
        self.gap = self._draw_gap()
