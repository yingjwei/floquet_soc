# -*- coding: utf-8 -*-
"""Floquet solvers (stage B).

Implemented and validated against each other / analytic limits:
  * evolution.py  — direct time evolution U(T), quasienergies, Ebar, wspec;
  * sambe.py      — extended-space Sambe Hamiltonian (independent cross-check);
  * effective.py  — high-frequency van Vleck expansion (validity estimated);
  * dispatch.py   — solver dispatch ``hamiltonian_fn`` (static / effective /
                    sambe / van_vleck / self_energy).
"""
from .evolution import (floquet_modes, quasienergies, mean_energies,
                        fold_quasienergy)
from .continuity import (match_modes, match_states, track_states,
                         track_field_continuation, classify_floquet_modes,
                         unfold_quasienergies, select_window_states)
from .sambe import (fourier_components, sambe_matrix, sambe_modes,
                    sambe_vs_evolution)
from .effective import (effective_hamiltonian, effective_bands,
                        effective_split_error, HighFrequencyNotValid)
from .dispatch import SolverDispatchError, hamiltonian_fn

__all__ = ["floquet_modes", "quasienergies", "mean_energies",
           "fold_quasienergy",
           "match_modes", "match_states", "track_states",
           "track_field_continuation", "classify_floquet_modes",
           "unfold_quasienergies",
           "select_window_states",
           "fourier_components", "sambe_matrix", "sambe_modes",
           "sambe_vs_evolution", "effective_hamiltonian", "effective_bands",
           "effective_split_error", "HighFrequencyNotValid",
           "SolverDispatchError", "hamiltonian_fn"]
