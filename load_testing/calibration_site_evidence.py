"""Validate the site adapter contract for nominal capacity calibration.

The site adapter must collect real discovery and edge observations. This module
checks the returned metadata; it cannot prove the site collector's coverage.
"""
import math


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def verify_interval_evidence(report, summary):
    if not isinstance(report, dict) or report.get('verified') is not True:
        raise RuntimeError('site evidence unverified')
    interval = report.get('interval')
    origin, duration = summary.get('measurement_origin'), summary.get('planned_seconds')
    if (not isinstance(interval, dict) or not _finite(origin) or not _finite(duration)
            or not _finite(interval.get('start')) or abs(interval['start'] - origin) > .25
            or not _finite(interval.get('measurement_seconds'))
            or interval['measurement_seconds'] != duration):
        raise RuntimeError('site evidence interval mismatch')
    refs = report.get('evidence_refs')
    if not isinstance(refs, list) or not refs or any(not isinstance(x, str) or not x.strip() for x in refs):
        raise RuntimeError('site evidence references missing')
    return report


def verify_discovery(report, summary):
    verify_interval_evidence(report, summary)
    if report.get('discovery_stable') is not True:
        raise RuntimeError('nominal capacity not certified: discovery instability or missing evidence; preserve as diagnostic')
    return report


def verify_candidates(report, summary, bounds):
    verify_interval_evidence(report, summary)
    ranked = report.get('ranked_services')
    if not isinstance(ranked, list) or not ranked or any(not isinstance(n, str) or not n for n in ranked):
        raise RuntimeError('missing downstream candidate ranking')
    eligible = list(dict.fromkeys(n for n in ranked if n in bounds))
    if not eligible:
        raise RuntimeError('no approved downstream scaling targets; audit eligibility or non-scalable dependency')
    return eligible
