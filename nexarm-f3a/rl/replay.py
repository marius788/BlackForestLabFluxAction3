"""Only release an episode into Lab 12 replay once the simulator finished it cleanly."""

from __future__ import annotations


def fold_episode(course, transitions, info, gamma=0.99, n_step=3):
    """Discard a solver failure including its prefix. Keep ordinary failures and timeout bootstraps."""
    if info.get("failed_checks") == "physics_stable":
        return []
    if not transitions or not transitions[-1][-1]:
        raise ValueError("Cannot commit an unfinished episode")
    if n_step < 1:
        raise ValueError("n_step must be positive")
    return [course.nstep_transitions(transitions[i:i + n_step], gamma, n_step)
            for i in range(len(transitions))]
