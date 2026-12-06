"""Joint, conservative identity assignment for a live group of person tracks.

Adapted without algorithm changes from the local SENTRY AI project,
ai_vision/src/identity/crowd_assignment.py (2026-11-15 integration).

Rows are incoming tracks; columns are existing global identities. Finite scores
at or above ``uncertainty_threshold`` participate in the assignment, including
scores below a row's publish threshold. This matters when another person offers
a plausible alternative claim on an otherwise apparently unique identity.

The maximum-weight one-to-one assignment includes one unmatched option per row.
For each selected real edge, its confidence margin is the loss of total score
when that edge is forbidden and the entire assignment is solved again. A close
alternative is left unresolved; row/column iteration order never breaks a tie
into a published identity. Existing recorded/sequential identity policy does not
use this module.
"""

import lap
import numpy as np


def assign_identities(scores, match_threshold, uncertainty_threshold, margin=0.08):
    """Return row-ordered decisions from a joint maximum-weight assignment.

    ``match_threshold`` is a scalar or a length-rows vector. NaN and infinite
    scores represent unavailable pairs. Decisions contain ``candidate`` (column
    index only for MATCH), ``status``, ``similarity``, and global ``margin``.
    NO_MATCH means no plausible score; UNCERTAIN means scores remain below the
    publish point; AMBIGUOUS means close alternative identities for this row;
    CONFLICT means another row can plausibly claim the same identity. Unmatched
    rows never receive another row's published identity.
    """
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("scores must be a two-dimensional matrix")
    rows, columns = values.shape
    thresholds = np.asarray(match_threshold, dtype=np.float64)
    if thresholds.ndim == 0:
        thresholds = np.full(rows, float(thresholds))
    elif thresholds.shape != (rows,):
        raise ValueError("match_threshold must be a scalar or one value per row")
    uncertain = float(uncertainty_threshold)
    required_margin = float(margin)
    if (not np.isfinite(uncertain) or not np.isfinite(required_margin)
            or required_margin < 0 or not np.all(np.isfinite(thresholds))
            or np.any(thresholds < uncertain)):
        raise ValueError("thresholds and margin must be finite; match >= uncertainty and margin >= 0")
    if rows == 0:
        return []

    finite = np.isfinite(values)
    plausible = finite & (values >= uncertain)
    # A complete dummy assignment always costs zero. Thus a positive forbidden
    # cost larger than every possible total improvement cannot enter a solution.
    forbidden = 1.0 + float(np.abs(values[plausible]).sum())
    costs = np.zeros((rows, columns + rows), dtype=np.float64)
    costs[:, :columns] = np.where(plausible, -values, forbidden)

    def solve(matrix):
        cost, assignment, reverse = lap.lapjv(matrix, extend_cost=True)
        return -float(cost), assignment, reverse

    total, assignment, _ = solve(costs)
    decisions = []
    for row, column in enumerate(assignment):
        available = values[row, finite[row]]
        best = float(available.max()) if available.size else None
        decision = {"candidate": None, "status": "NO_MATCH", "similarity": best, "margin": None}
        if not plausible[row].any():
            decisions.append(decision)
            continue
        if best < thresholds[row]:
            decision["status"] = "UNCERTAIN"
            decisions.append(decision)
            continue
        if column < 0 or column >= columns or not plausible[row, column]:
            decision["status"] = "CONFLICT"
            decisions.append(decision)
            continue

        score = float(values[row, column])
        alternative_costs = costs.copy()
        alternative_costs[row, column] = forbidden
        alternate_total, _, reverse = solve(alternative_costs)
        gap = max(0.0, total - alternate_total)
        decision.update(similarity=score, margin=gap)
        if score < thresholds[row]:
            # A better-scoring identity for this row was allocated to somebody
            # else. The chosen weak edge must not be published as that identity.
            decision["status"] = "CONFLICT"
        elif gap + 1e-12 < required_margin or gap <= 1e-12:
            other_claimant = reverse[column]
            decision["status"] = "CONFLICT" if 0 <= other_claimant < rows and other_claimant != row else "AMBIGUOUS"
        else:
            decision.update(candidate=int(column), status="MATCH")
        decisions.append(decision)
    return decisions
