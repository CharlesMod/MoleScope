"""Quantitative E. coli 70S Ribosome Translation Elongation & Kinetic Proofreading Engine.

Implements the experimentally parameterized 37 C bacterial elongation cycle from Marina Rodnina's
group (Gromadski & Rodnina Mol Cell 2004; Wohlgemuth et al. PNAS 2010 / Phil Trans B 2011;
Savelsbergh et al. Mol Cell 2003; Rudorf et al. PLoS Comput Biol 2014):

  IDLE_EMPTY_A -> INITIAL_BINDING <-> CODON_RECOGNITION -> GTP_HYDROLYSIS
               -> PROOFREADING -> (reject -> IDLE_EMPTY_A | accommodate -> PEPTIDYL_TRANSFER)
               -> PRE_TRANSLOCATION (30S ratchet -6 deg, EF-G.GTP hydrolysis)
               -> POST_TRANSLOCATION (30S head swivel +5 deg, EF-G.GDP release) -> IDLE_EMPTY_A

Key biophysical invariants enforced by construction:
1. ONE true biological clock `t_bio_s` advanced strictly by Gillespie KMC exponential waiting times.
2. Two-stage Hopfield-Ninio kinetic proofreading: near-cognate tRNAs face both initial selection
   (codon recognition) and post-GTP-hydrolysis proofreading rejection, yielding emergent error rates
   ~1e-4 to 1e-3 and energy cost >2.0 GTP/aa.
3. Exact integer mass & nucleotide conservation:
     GTP_consumed == GDP_produced == Pi_produced
                  == 2 * aa_incorporated + proofreading_rejections + in_flight_gtp_spent
4. Mechanistic drug & thermodynamic perturbations:
   - Streptomycin: stabilizes near-cognate decoding & slows cognate proofreading (error jump 10-100x)
   - Fusidic acid: locks EF-G.GDP on the post-translocation ribosome
   - Chloramphenicol: inhibits peptidyl transfer at the 23S PTC
   - Low GTP / High GDP: reduces active ternary-complex & EF-G.GTP fractions thermodynamically
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np

# Standard genetic code (RNA codons -> 1-letter amino acid, '*' = stop)
GENETIC_CODE: dict[str, str] = {
    "UUU": "F", "UUC": "F", "UUA": "L", "UUG": "L",
    "CUU": "L", "CUC": "L", "CUA": "L", "CUG": "L",
    "AUU": "I", "AUC": "I", "AUA": "I", "AUG": "M",
    "GUU": "V", "GUC": "V", "GUA": "V", "GUG": "V",
    "UCU": "S", "UCC": "S", "UCA": "S", "UCG": "S",
    "CCU": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACU": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCU": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "UAU": "Y", "UAC": "Y", "UAA": "*", "UAG": "*",
    "CAU": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAU": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAU": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "UGU": "C", "UGC": "C", "UGA": "*", "UGG": "W",
    "CGU": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGU": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGU": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

# Real E. coli tufA (EF-Tu) N-terminal coding sequence (60 sense codons, no premature stop)
ECOLI_TUFA_MRNA: str = (
    "AUGUCUAAAGAAAAGUUUGAACGUACAAAACCGCACGUUAACGUUGGUACUAUCGGCCAC"
    "GUUGACCACGGUAAAACAACUCUGACCGCUGCAAUCACUACCGUACUGGCUAAAACCUAU"
    "GGCGGUGCUGCUCGCGCAUUCGACCAGAUCGAUAACGCGCCGGAAGAAAAAGCUCGUGGU"
)

DG_GTP_KCAL = -12.0  # Physiological Delta G of GTP hydrolysis at 37 C (kcal/mol)


class ElongationState(IntEnum):
    IDLE_EMPTY_A = 0
    INITIAL_BINDING = 1
    CODON_RECOGNITION = 2
    GTP_HYDROLYSIS = 3
    PROOFREADING = 4
    PEPTIDYL_TRANSFER = 5
    PRE_TRANSLOCATION = 6
    POST_TRANSLOCATION = 7


STATE_NAMES = [s.name for s in ElongationState]


class EventKind(IntEnum):
    TC_BIND_COG = 0
    TC_BIND_NEAR = 1
    TC_REJECT_INITIAL = 2
    CODON_RECOGNIZE = 3
    TC_REJECT_DECODING = 4
    GTP_HYDROLYZE_EFTU = 5
    EFTU_RELEASE = 6
    PROOFREAD_REJECT = 7
    ACCOMMODATE = 8
    PEPTIDE_BOND_OK = 9
    PEPTIDE_BOND_ERROR = 10
    GTP_HYDROLYZE_EFG_TRANSLOCATE = 11
    EFG_GDP_RELEASE = 12


@dataclass
class PhysiologyConfig:
    """Physiological concentrations, drug perturbations, and cited 37 C Rodnina rate constants."""

    temperature_k: float = 310.15
    # Nucleotide pools (mM) — physiological E. coli: ~1.5 mM GTP, ~0.15 mM GDP, ~10 mM Pi
    gtp_mm: float = 1.5
    gdp_mm: float = 0.15
    pi_mm: float = 10.0
    # Relative affinity of EF-Tu/EF-G for GDP vs GTP (competitive inhibition)
    gdp_inhibition_ratio: float = 2.0

    # Effective arrival rates at the A-site (1/s) for cognate & near-cognate ternary complexes
    # At physiological 37 C E. coli ([TC_cog] ~ 4 uM, k_on ~ 40 uM^-1 s^-1; Rudorf et al. 2014)
    k_bind_cog_base: float = 160.0
    k_bind_near_base: float = 640.0  # ~4x more near-cognate ternary complexes in cytoplasm
    rt_capture_efficiency: float = 1.0  # Calibratable via Vulkan RT-Core 7K00 A-site docking

    # Cited Rodnina / Rudorf 37 C E. coli elementary rate constants (1/s)
    # (Wohlgemuth et al. PNAS 2010; Rudorf et al. PLoS Comput Biol 2014 Table 1)
    k_off_init: float = 700.0        # k_-1: initial binding dissociation
    k_recog_fwd: float = 1500.0      # k_2:  initial binding -> codon recognition
    k_recog_off_cog: float = 0.5     # k_-2 (cog): cognate stays locked in decoding center
    k_recog_off_near: float = 400.0  # k_-2 (near): near-cognate rapidly dissociates (~2.5 ms)
    k_gtpase_cog: float = 500.0      # k_3 (cog): rapid EF-Tu GTPase activation
    k_gtpase_near: float = 3.5       # k_3 (near): ~140x slower GTPase activation
    k_eftu_rel: float = 180.0        # k_4: Pi + EF-Tu.GDP release -> proofreading
    k_accomm_cog: float = 250.0      # k_5 (cog): rapid A-site accommodation
    k_accomm_near: float = 2.5       # k_5 (near): slow accommodation
    k_proof_rej_cog: float = 0.6     # k_7 (cog): rare cognate proofreading drop-off
    k_proof_rej_near: float = 150.0  # k_7 (near): rapid near-cognate rejection (spends 1 GTP!)
    k_pep_transfer: float = 250.0    # k_pep: PTC peptidyl transfer
    k_translocate_base: float = 160.0 # k_EFG: EF-G.GTP binding + hydrolysis + translocation
    k_efg_release: float = 120.0     # k_rel: EF-G.GDP release -> classical IDLE_EMPTY_A

    # Drug perturbations (0.0 = absent, 1.0 = saturating physiological dose)
    streptomycin: float = 0.0        # Error-inducing aminoglycoside (decoding center A1492/1493)
    fusidic_acid: float = 0.0        # Traps EF-G.GDP on post-translocation ribosome
    chloramphenicol: float = 0.0     # Blocks PTC peptidyl transfer

    # Initial discrete reservoir size for exact integer ledger tracking
    initial_gtp_pool: int = 1_000_000
    initial_gdp_pool: int = 100_000
    initial_pi_pool: int = 500_000

    def gtp_active_fraction(self) -> float:
        """Fractional occupancy of EF-Tu / EF-G with GTP vs competitive GDP inhibition."""
        if self.gtp_mm <= 0.0:
            return 0.0
        denom = self.gtp_mm + self.gdp_inhibition_ratio * max(self.gdp_mm, 0.0) + 0.05
        return float(self.gtp_mm / denom)

    def effective_rates(self) -> dict[str, float]:
        """Compute effective 1/s propensities including thermodynamic GTP/GDP & drug effects."""
        f_gtp = self.gtp_active_fraction()
        cap = max(self.rt_capture_efficiency, 1e-4)

        # Streptomycin (Gromadski & Rodnina 2004): stabilizes near-cognate codon recognition,
        # accelerates near-cognate GTPase & accommodation, yielding ~40-80x higher missense rate.
        strep = max(0.0, min(1.0, self.streptomycin))
        k_recog_off_near = self.k_recog_off_near / (1.0 + 3.0 * strep)
        k_gtpase_near = self.k_gtpase_near * (1.0 + 4.0 * strep)
        k_gtpase_cog = self.k_gtpase_cog / (1.0 + 0.4 * strep)
        k_accomm_near = self.k_accomm_near * (1.0 + 3.0 * strep)
        k_proof_rej_near = self.k_proof_rej_near / (1.0 + 1.5 * strep)

        # Fusidic acid: slows EF-G.GDP dissociation ~500x -> traps ribosome in POST_TRANSLOCATION
        fus = max(0.0, min(1.0, self.fusidic_acid))
        k_efg_release = self.k_efg_release / (1.0 + 600.0 * fus)

        # Chloramphenicol: inhibits PTC peptidyl transfer ~600x -> traps in PEPTIDYL_TRANSFER
        chl = max(0.0, min(1.0, self.chloramphenicol))
        k_pep = self.k_pep_transfer / (1.0 + 600.0 * chl)

        return {
            "k_bind_cog": self.k_bind_cog_base * f_gtp * cap,
            "k_bind_near": self.k_bind_near_base * f_gtp * cap,
            "k_off_init": self.k_off_init,
            "k_recog_fwd": self.k_recog_fwd,
            "k_recog_off_cog": self.k_recog_off_cog,
            "k_recog_off_near": k_recog_off_near,
            "k_gtpase_cog": k_gtpase_cog,
            "k_gtpase_near": k_gtpase_near,
            "k_eftu_rel": self.k_eftu_rel,
            "k_accomm_cog": self.k_accomm_cog,
            "k_accomm_near": k_accomm_near,
            "k_proof_rej_cog": self.k_proof_rej_cog,
            "k_proof_rej_near": k_proof_rej_near,
            "k_pep": k_pep,
            "k_translocate": self.k_translocate_base * f_gtp,
            "k_efg_release": k_efg_release,
        }


@dataclass
class ConservationLedger:
    """Exact integer nucleotide & free-energy accounting (zero phantom GTP allowed)."""

    gtp_initial: int
    gdp_initial: int
    pi_initial: int
    gtp_remaining: int = 0
    gdp_count: int = 0
    pi_count: int = 0
    gtp_hydrolyzed_eftu: int = 0
    gtp_hydrolyzed_efg: int = 0
    aa_incorporated: int = 0
    missense_errors: int = 0
    proofreading_rejections: int = 0
    initial_rejections: int = 0
    total_dg_kcal: float = 0.0

    def __post_init__(self) -> None:
        if self.gtp_remaining == 0 and self.gtp_initial > 0:
            self.gtp_remaining = self.gtp_initial
            self.gdp_count = self.gdp_initial
            self.pi_count = self.pi_initial

    def spend_gtp(self, source: str) -> None:
        self.gtp_remaining -= 1
        self.gdp_count += 1
        self.pi_count += 1
        if source == "eftu":
            self.gtp_hydrolyzed_eftu += 1
        else:
            self.gtp_hydrolyzed_efg += 1
        self.total_dg_kcal += DG_GTP_KCAL

    @property
    def gtp_consumed(self) -> int:
        return self.gtp_initial - self.gtp_remaining

    def assert_exact_conservation(self, state: ElongationState) -> None:
        """Verify strict stoichiometric & mass conservation to exact integer precision."""
        d_gtp = self.gtp_initial - self.gtp_remaining
        d_gdp = self.gdp_count - self.gdp_initial
        d_pi = self.pi_count - self.pi_initial
        assert d_gtp == d_gdp == d_pi, f"Nucleotide imbalance: dGTP={d_gtp}, dGDP={d_gdp}, dPi={d_pi}"
        assert d_gtp == self.gtp_hydrolyzed_eftu + self.gtp_hydrolyzed_efg

        # Count GTPs already spent on the current in-flight codon before completion
        in_flight = 0
        if state in (ElongationState.GTP_HYDROLYSIS, ElongationState.PROOFREADING, ElongationState.PEPTIDYL_TRANSFER):
            in_flight = 1
        elif state == ElongationState.PRE_TRANSLOCATION:
            in_flight = 1  # EF-Tu GTP spent; EF-G GTP not yet hydrolyzed
        elif state == ElongationState.POST_TRANSLOCATION:
            in_flight = 0  # both EF-Tu + EF-G GTPs already accounted for in aa_incorporated (which ticked at PTC)
            # Wait: aa_incorporated ticked at PEPTIDYL_TRANSFER (when only 1 GTP was spent);
            # EF-G spent the 2nd GTP on entering POST_TRANSLOCATION -> exact match with 2*aa!
        # Account for the half-step when aa_incorporated just incremented at PEPTIDYL_TRANSFER -> PRE_TRANSLOCATION
        expected = 2 * self.aa_incorporated + self.proofreading_rejections
        if state in (ElongationState.GTP_HYDROLYSIS, ElongationState.PROOFREADING, ElongationState.PEPTIDYL_TRANSFER):
            expected += 1
        elif state == ElongationState.PRE_TRANSLOCATION:
            expected -= 1  # aa_incorporated already +1, EF-G GTP still pending!
        assert d_gtp == expected, (
            f"Stoichiometry mismatch in {state.name}: dGTP={d_gtp} vs expected={expected} "
            f"(aa={self.aa_incorporated}, rej={self.proofreading_rejections})"
        )


def _state_mechanics(state: ElongationState) -> tuple[float, float]:
    """Map discrete biochemical state -> physical 30S ratchet (0..1) and 30S head swivel (0..1)."""
    if state == ElongationState.PRE_TRANSLOCATION:
        return (1.0, 0.35)   # Full -6 deg intersubunit ratchet, hybrid A/P & P/E
    if state == ElongationState.POST_TRANSLOCATION:
        return (0.45, 1.0)   # 30S head swivels +5 deg during EF-G.GDP translocation/release
    if state in (ElongationState.CODON_RECOGNITION, ElongationState.GTP_HYDROLYSIS):
        return (0.12, 0.20)  # Subtle decoding-center domain closure
    if state == ElongationState.PEPTIDYL_TRANSFER:
        return (0.35, 0.15)  # Accommodation -> entering rotated state
    return (0.0, 0.0)        # Classical 0 deg state


class RibosomeTranslationSim:
    """Single-ribosome continuous-time Gillespie KMC translation simulator with full event ledger."""

    def __init__(
        self,
        mrna: str = ECOLI_TUFA_MRNA,
        config: PhysiologyConfig | None = None,
        seed: int = 2026,
    ) -> None:
        self.mrna = mrna.upper().replace("T", "U")
        self.codons = [self.mrna[i : i + 3] for i in range(0, len(self.mrna) - 2, 3)]
        if not self.codons:
            raise ValueError("mRNA must contain at least one 3-nt codon")
        self.config = config or PhysiologyConfig()
        self.rng = np.random.default_rng(seed)

        self.t_bio_s: float = 0.0
        self.state: ElongationState = ElongationState.IDLE_EMPTY_A
        self.codon_idx: int = 0
        self.bound_is_cognate: bool = True
        self.bound_aa: str = ""
        self.last_event: str = "INIT"
        self.peptide: list[str] = []
        self.error_positions: list[int] = []
        self.ledger = ConservationLedger(
            gtp_initial=self.config.initial_gtp_pool,
            gdp_initial=self.config.initial_gdp_pool,
            pi_initial=self.config.initial_pi_pool,
        )

        # Append-only trajectories for Zarr v3 export & Microscope replay
        self.events: list[dict[str, Any]] = []
        self.frames: list[dict[str, Any]] = []
        self._record_frame()

    def _record_frame(self) -> None:
        r_u, h_u = _state_mechanics(self.state)
        self.frames.append(
            {
                "t_bio_s": self.t_bio_s,
                "state_id": int(self.state),
                "state_name": self.state.name,
                "last_event": self.last_event,
                "codon_idx": self.codon_idx,
                "codon": self.codons[self.codon_idx % len(self.codons)],
                "bound_is_cognate": bool(self.bound_is_cognate),
                "bound_aa": self.bound_aa,
                "ratchet_u": r_u,
                "head_u": h_u,
                "gtp_used": self.ledger.gtp_consumed,
                "aa_count": self.ledger.aa_incorporated,
                "errors": self.ledger.missense_errors,
                "rejections": self.ledger.proofreading_rejections,
                "peptide_tail": "".join(self.peptide[-24:]),
            }
        )

    def _log_event(self, kind: EventKind, dg_kcal: float = 0.0) -> None:
        self.events.append(
            {
                "t_bio_s": self.t_bio_s,
                "event_id": int(kind),
                "event_name": kind.name,
                "codon_idx": self.codon_idx,
                "dg_kcal": dg_kcal,
            }
        )

    def _pick_missense_aa(self, correct_aa: str) -> str:
        alts = [a for a in "ACDEFGHIKLMNPQRSTVWY" if a != correct_aa]
        return alts[int(self.rng.integers(0, len(alts)))]

    def step_event(self, record_frame: bool = True, t_max: float | None = None) -> bool:
        """Advance biological time by one exact Gillespie KMC event.

        If `t_max` is given and the sampled waiting time would exceed `t_max`, the clock
        advances exactly to `t_max` without executing the future transition (exact by the
        memoryless property of exponential waiting times) and returns False.
        """
        r = self.config.effective_rates()
        transitions: list[tuple[float, EventKind]] = []

        st = self.state
        if st == ElongationState.IDLE_EMPTY_A:
            if self.ledger.gtp_remaining > 0:
                if r["k_bind_cog"] > 0.0:
                    transitions.append((r["k_bind_cog"], EventKind.TC_BIND_COG))
                if r["k_bind_near"] > 0.0:
                    transitions.append((r["k_bind_near"], EventKind.TC_BIND_NEAR))
        elif st == ElongationState.INITIAL_BINDING:
            transitions.append((r["k_off_init"], EventKind.TC_REJECT_INITIAL))
            transitions.append((r["k_recog_fwd"], EventKind.CODON_RECOGNIZE))
        elif st == ElongationState.CODON_RECOGNITION:
            if self.bound_is_cognate:
                transitions.append((r["k_recog_off_cog"], EventKind.TC_REJECT_DECODING))
                transitions.append((r["k_gtpase_cog"], EventKind.GTP_HYDROLYZE_EFTU))
            else:
                transitions.append((r["k_recog_off_near"], EventKind.TC_REJECT_DECODING))
                transitions.append((r["k_gtpase_near"], EventKind.GTP_HYDROLYZE_EFTU))
        elif st == ElongationState.GTP_HYDROLYSIS:
            transitions.append((r["k_eftu_rel"], EventKind.EFTU_RELEASE))
        elif st == ElongationState.PROOFREADING:
            if self.bound_is_cognate:
                transitions.append((r["k_accomm_cog"], EventKind.ACCOMMODATE))
                transitions.append((r["k_proof_rej_cog"], EventKind.PROOFREAD_REJECT))
            else:
                transitions.append((r["k_accomm_near"], EventKind.ACCOMMODATE))
                transitions.append((r["k_proof_rej_near"], EventKind.PROOFREAD_REJECT))
        elif st == ElongationState.PEPTIDYL_TRANSFER:
            ev = EventKind.PEPTIDE_BOND_OK if self.bound_is_cognate else EventKind.PEPTIDE_BOND_ERROR
            transitions.append((r["k_pep"], ev))
        elif st == ElongationState.PRE_TRANSLOCATION:
            if self.ledger.gtp_remaining > 0 and r["k_translocate"] > 0.0:
                transitions.append((r["k_translocate"], EventKind.GTP_HYDROLYZE_EFG_TRANSLOCATE))
        elif st == ElongationState.POST_TRANSLOCATION:
            transitions.append((r["k_efg_release"], EventKind.EFG_GDP_RELEASE))

        total_rate = sum(rate for rate, _ in transitions)
        if total_rate <= 0.0:
            if t_max is not None and t_max > self.t_bio_s:
                self.t_bio_s = t_max
                if record_frame:
                    self._record_frame()
            return False

        # Exact Gillespie waiting time: dt ~ Exp(total_rate)
        u1 = max(float(self.rng.random()), 1e-15)
        dt = -math.log(u1) / total_rate
        if t_max is not None and (self.t_bio_s + dt) > t_max:
            self.t_bio_s = t_max
            if record_frame:
                self._record_frame()
            return False
        self.t_bio_s += dt

        # Sample event proportional to propensity
        u2 = float(self.rng.random()) * total_rate
        acc = 0.0
        chosen = transitions[-1][1]
        for rate, ev in transitions:
            acc += rate
            if u2 <= acc:
                chosen = ev
                break

        # Apply exact state transition & thermodynamic ledger update
        self.last_event = chosen.name
        codon_now = self.codons[self.codon_idx % len(self.codons)]
        true_aa_now = GENETIC_CODE.get(codon_now, "A")
        if chosen == EventKind.TC_BIND_COG:
            self.bound_is_cognate = True
            self.bound_aa = true_aa_now
            self.state = ElongationState.INITIAL_BINDING
            self._log_event(chosen)
        elif chosen == EventKind.TC_BIND_NEAR:
            self.bound_is_cognate = False
            self.bound_aa = self._pick_missense_aa(true_aa_now)
            self.state = ElongationState.INITIAL_BINDING
            self._log_event(chosen)
        elif chosen in (EventKind.TC_REJECT_INITIAL, EventKind.TC_REJECT_DECODING):
            self.ledger.initial_rejections += 1
            self.state = ElongationState.IDLE_EMPTY_A
            self._log_event(chosen)
        elif chosen == EventKind.CODON_RECOGNIZE:
            self.state = ElongationState.CODON_RECOGNITION
            self._log_event(chosen)
        elif chosen == EventKind.GTP_HYDROLYZE_EFTU:
            self.ledger.spend_gtp("eftu")
            self.state = ElongationState.GTP_HYDROLYSIS
            self._log_event(chosen, DG_GTP_KCAL)
        elif chosen == EventKind.EFTU_RELEASE:
            self.state = ElongationState.PROOFREADING
            self._log_event(chosen)
        elif chosen == EventKind.PROOFREAD_REJECT:
            self.ledger.proofreading_rejections += 1
            self.state = ElongationState.IDLE_EMPTY_A
            self._log_event(chosen)
        elif chosen == EventKind.ACCOMMODATE:
            self.state = ElongationState.PEPTIDYL_TRANSFER
            self._log_event(chosen)
        elif chosen in (EventKind.PEPTIDE_BOND_OK, EventKind.PEPTIDE_BOND_ERROR):
            if chosen == EventKind.PEPTIDE_BOND_ERROR:
                aa = self.bound_aa or self._pick_missense_aa(true_aa_now)
                self.ledger.missense_errors += 1
                self.error_positions.append(len(self.peptide))
            else:
                aa = self.bound_aa or true_aa_now
            self.peptide.append(aa)
            self.ledger.aa_incorporated += 1
            self.state = ElongationState.PRE_TRANSLOCATION
            self._log_event(chosen)
        elif chosen == EventKind.GTP_HYDROLYZE_EFG_TRANSLOCATE:
            self.ledger.spend_gtp("efg")
            self.codon_idx += 1
            self.state = ElongationState.POST_TRANSLOCATION
            self._log_event(chosen, DG_GTP_KCAL)
        elif chosen == EventKind.EFG_GDP_RELEASE:
            self.bound_aa = ""
            self.state = ElongationState.IDLE_EMPTY_A
            self._log_event(chosen)

        if record_frame:
            self._record_frame()
        return True

    def run_for_codons(self, target_aa: int, max_events: int = 500_000, record_frames: bool = True) -> dict[str, Any]:
        """Run until `target_aa` amino acids have been incorporated (or `max_events` hit)."""
        n_ev = 0
        while self.ledger.aa_incorporated < target_aa and n_ev < max_events:
            if not self.step_event(record_frame=record_frames):
                break
            n_ev += 1
        # Finish post-translocation so ledger closes cleanly at codon boundary when possible
        while self.state != ElongationState.IDLE_EMPTY_A and n_ev < max_events + 10:
            if not self.step_event(record_frame=record_frames):
                break
            n_ev += 1
        self.ledger.assert_exact_conservation(self.state)
        return self.summary()

    def run_for_time(self, duration_s: float, max_events: int = 500_000, record_frames: bool = True) -> dict[str, Any]:
        """Run for exactly `duration_s` seconds of biological time (memoryless truncation at `t_end`)."""
        t_end = self.t_bio_s + duration_s
        n_ev = 0
        while self.t_bio_s < t_end and n_ev < max_events:
            if not self.step_event(record_frame=record_frames, t_max=t_end):
                break
            n_ev += 1
        self.ledger.assert_exact_conservation(self.state)
        return self.summary()

    def summary(self) -> dict[str, Any]:
        aa = self.ledger.aa_incorporated
        t = max(self.t_bio_s, 1e-12)
        return {
            "t_bio_s": self.t_bio_s,
            "state": self.state.name,
            "aa_incorporated": aa,
            "elongation_rate_aa_per_s": aa / t if aa > 0 else 0.0,
            "gtp_consumed": self.ledger.gtp_consumed,
            "gtp_per_aa": (self.ledger.gtp_consumed / aa) if aa > 0 else 0.0,
            "missense_errors": self.ledger.missense_errors,
            "error_rate": (self.ledger.missense_errors / aa) if aa > 0 else 0.0,
            "proofreading_rejections": self.ledger.proofreading_rejections,
            "initial_rejections": self.ledger.initial_rejections,
            "total_dg_kcal": self.ledger.total_dg_kcal,
            "peptide": "".join(self.peptide),
            "error_positions": list(self.error_positions),
        }


def run_ensemble_kinetics(
    config: PhysiologyConfig | None = None,
    n_replicas: int = 256,
    codons_per_replica: int = 120,
    seed: int = 2026,
) -> dict[str, Any]:
    """Fast vectorized ensemble Gillespie runner across `n_replicas` parallel ribosomes.

    Translates `n_replicas * codons_per_replica` (e.g. 30,720) codons in ~50 ms so rare
    ~1e-4 to 1e-3 missense error rates and drug dose-response curves converge cleanly.
    """
    cfg = config or PhysiologyConfig()
    r = cfg.effective_rates()
    rng = np.random.default_rng(seed)

    # Vectorized state arrays across all R parallel ribosomes
    state = np.full(n_replicas, int(ElongationState.IDLE_EMPTY_A), dtype=np.int32)
    is_cog = np.ones(n_replicas, dtype=bool)
    t_bio = np.zeros(n_replicas, dtype=np.float64)
    aa_cnt = np.zeros(n_replicas, dtype=np.int64)
    gtp_cnt = np.zeros(n_replicas, dtype=np.int64)
    err_cnt = np.zeros(n_replicas, dtype=np.int64)
    rej_cnt = np.zeros(n_replicas, dtype=np.int64)

    # Pre-unpack rate constants for hot loop
    k_bc, k_bn = r["k_bind_cog"], r["k_bind_near"]
    k_oi, k_rf = r["k_off_init"], r["k_recog_fwd"]
    k_roc, k_ron = r["k_recog_off_cog"], r["k_recog_off_near"]
    k_gc, k_gn = r["k_gtpase_cog"], r["k_gtpase_near"]
    k_er = r["k_eftu_rel"]
    k_ac, k_an = r["k_accomm_cog"], r["k_accomm_near"]
    k_prc, k_prn = r["k_proof_rej_cog"], r["k_proof_rej_near"]
    k_pep = r["k_pep"]
    k_tr = r["k_translocate"]
    k_efgr = r["k_efg_release"]

    max_iters = codons_per_replica * 200
    for _ in range(max_iters):
        active = (aa_cnt < codons_per_replica) | (state != int(ElongationState.IDLE_EMPTY_A))
        if not np.any(active):
            break
        idx = np.nonzero(active)[0]
        st = state[idx]
        cg = is_cog[idx]

        # Compute primary (r1) and secondary (r2) branch rates for every active replica
        r1 = np.zeros(len(idx), dtype=np.float64)
        r2 = np.zeros(len(idx), dtype=np.float64)

        m0 = st == 0
        r1[m0] = k_bc
        r2[m0] = k_bn

        m1 = st == 1
        r1[m1] = k_rf
        r2[m1] = k_oi

        m2c = (st == 2) & cg
        r1[m2c] = k_gc
        r2[m2c] = k_roc
        m2n = (st == 2) & (~cg)
        r1[m2n] = k_gn
        r2[m2n] = k_ron

        m3 = st == 3
        r1[m3] = k_er

        m4c = (st == 4) & cg
        r1[m4c] = k_ac
        r2[m4c] = k_prc
        m4n = (st == 4) & (~cg)
        r1[m4n] = k_an
        r2[m4n] = k_prn

        m5 = st == 5
        r1[m5] = k_pep

        m6 = st == 6
        r1[m6] = k_tr

        m7 = st == 7
        r1[m7] = k_efgr

        rtot = r1 + r2
        live = rtot > 0.0
        if not np.any(live):
            break

        u1 = np.maximum(rng.random(len(idx)), 1e-15)
        dt = np.where(live, -np.log(u1) / np.where(live, rtot, 1.0), 0.0)
        t_bio[idx] += dt

        take_r1 = (rng.random(len(idx)) * rtot) <= r1

        # Apply state transitions
        # 0 -> 1 (r1=cog, r2=near)
        if np.any(m0):
            i0 = idx[m0]
            state[i0] = 1
            is_cog[i0] = take_r1[m0]
        # 1 -> 2 (r1) or 0 (r2)
        if np.any(m1):
            i1 = idx[m1]
            state[i1] = np.where(take_r1[m1], 2, 0)
        # 2 -> 3 (r1, spend GTP) or 0 (r2)
        m2 = st == 2
        if np.any(m2):
            i2 = idx[m2]
            go3 = take_r1[m2]
            state[i2] = np.where(go3, 3, 0)
            gtp_cnt[i2[go3]] += 1
        # 3 -> 4
        if np.any(m3):
            state[idx[m3]] = 4
        # 4 -> 5 (r1=accommodate) or 0 (r2=proofread reject)
        m4 = st == 4
        if np.any(m4):
            i4 = idx[m4]
            acc = take_r1[m4]
            state[i4] = np.where(acc, 5, 0)
            rej_cnt[i4[~acc]] += 1
        # 5 -> 6 (peptide bond!)
        if np.any(m5):
            i5 = idx[m5]
            state[i5] = 6
            aa_cnt[i5] += 1
            err_cnt[i5[~cg[m5]]] += 1
        # 6 -> 7 (EF-G GTP hydrolysis)
        if np.any(m6):
            i6 = idx[m6]
            state[i6] = 7
            gtp_cnt[i6] += 1
        # 7 -> 0
        if np.any(m7):
            state[idx[m7]] = 0

    total_aa = int(aa_cnt.sum())
    total_gtp = int(gtp_cnt.sum())
    total_err = int(err_cnt.sum())
    total_rej = int(rej_cnt.sum())
    total_t = float(t_bio.sum())

    return {
        "n_replicas": n_replicas,
        "total_aa": total_aa,
        "total_t_bio_s": total_t,
        "elongation_rate_aa_per_s": total_aa / max(total_t, 1e-12),
        "gtp_per_aa": total_gtp / max(total_aa, 1),
        "error_rate": total_err / max(total_aa, 1),
        "total_errors": total_err,
        "total_rejections": total_rej,
        "mean_replica_time_s": float(t_bio.mean()),
    }


def measure_state_occupancy(
    config: PhysiologyConfig | None = None,
    duration_s: float = 5.0,
    n_replicas: int = 128,
    seed: int = 2026,
) -> dict[str, Any]:
    """Measure steady-state fractional occupancy across the 8 ElongationStates at `duration_s`."""
    cfg = config or PhysiologyConfig()
    counts = np.zeros(len(ElongationState), dtype=np.int64)
    total_aa = 0
    for i in range(n_replicas):
        sim = RibosomeTranslationSim(config=cfg, seed=seed + i)
        sim.run_for_time(duration_s=duration_s, record_frames=False)
        counts[int(sim.state)] += 1
        total_aa += sim.ledger.aa_incorporated
    fractions = {STATE_NAMES[i]: float(counts[i] / n_replicas) for i in range(len(ElongationState))}
    dominant = STATE_NAMES[int(np.argmax(counts))]
    return {
        "duration_s": duration_s,
        "n_replicas": n_replicas,
        "dominant_state": dominant,
        "state_fractions": fractions,
        "mean_aa_per_s": total_aa / (n_replicas * duration_s),
    }


def calibrate_asite_capture_rt(
    n_probes: int = 8192,
    probe_radius_a: float = 1.8,
    cutoff_a: float = 5.5,
    shell_radius_a: float = 28.0,
    seed: int = 2026,
) -> dict[str, Any]:
    """Ground A-site ternary-complex capture geometry on real 7K00 via Vulkan RT-Core BVH.

    Samples `n_probes` molecular probes in the 30S decoding-center vestibule around `7K00`'s
    real 1.98 A A-site centroid, shoots short radial encounter rays into the GPU RT-Core
    TLAS/BLAS (all 4 articulated domains), and computes the steric-free encounter capture
    efficiency + electrostatic funneling score.
    """
    from molescope._core import PyActiveSiteEngine
    from molescope.structure import load_ribosome_7k00

    ribo = load_ribosome_7k00()
    eng = PyActiveSiteEngine()
    box_size = 500.0
    box_shift = np.array([250.0, 250.0, 250.0], dtype=np.float32)

    sids = []
    transforms = np.zeros((len(ribo.shell_domains), 3, 4), dtype=np.float32)
    for i, dom in enumerate(ribo.shell_domains):
        sid = eng.add_sphere_species(dom.as_packed_atom_spheres())
        sids.append(sid)
        transforms[i, :, :3] = np.eye(3, dtype=np.float32)
        transforms[i, :, 3] = dom.origin.astype(np.float32) + box_shift

    eng.build_scene(
        np.array(sids, dtype=np.uint32),
        transforms,
        box_size,
        ligand_radius=probe_radius_a,
        r_cut=cutoff_a,
        kappa=0.125,
        eps_r=78.5,
    )

    rng = np.random.default_rng(seed)
    a_site_world = ribo.a_site_center.astype(np.float32) + box_shift
    # Sample uniform spherical vestibule around the real 7K00 A-site decoding center
    dirs = rng.normal(size=(n_probes, 3)).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12
    radii_s = shell_radius_a * np.cbrt(rng.random(n_probes)).astype(np.float32)
    positions = a_site_world[None, :] + dirs * radii_s[:, None]
    # Short Brownian encounter step toward the A-site center (3.0 A)
    to_center = a_site_world[None, :] - positions
    to_center /= np.linalg.norm(to_center, axis=1, keepdims=True) + 1e-12
    displacements = (to_center * 3.0).astype(np.float32)

    radii = np.full(n_probes, probe_radius_a, dtype=np.float32)
    charges = np.full(n_probes, 0.25, dtype=np.float32)

    # Use rt_aabb so probes buried inside receptor rRNA/protein report exact t_hit == 0.0
    backend = "rt_aabb"
    got = eng.query_batch(
        positions, displacements, radii, charges, box_size, backend=backend, morton_sort=True, run_forces=True
    )

    nbr = got["neighbor_count"]
    t_hit = got["t_hit"]
    energies = got["energies"]

    # Accessible encounter: inside electrostatic/steric cutoff (nbr > 0), outside steric core
    # (t_hit > 1e-4) and thermally favorable / non-clashing (energy < +2.5 kcal/mol).
    buried_clash = (t_hit <= 1e-4) | (energies >= 2.5)
    accessible_encounter = (nbr > 0) & (~buried_clash)
    free_solvent = (nbr == 0) & (~buried_clash)

    encounter_frac = float(np.mean(accessible_encounter))
    clash_frac = float(np.mean(buried_clash))
    free_frac = float(np.mean(free_solvent))
    mean_e = float(np.mean(energies[accessible_encounter])) if np.any(accessible_encounter) else 0.0
    # Normalize capture efficiency around the measured 7K00 A-site vestibule encounter fraction
    capture_eff = float(np.clip(encounter_frac / 0.20, 0.5, 1.5))

    return {
        "source_id": ribo.provenance.source_id,
        "resolution_a": ribo.provenance.resolution_a,
        "backend": backend,
        "n_probes": n_probes,
        "a_site_center_a": ribo.a_site_center.tolist(),
        "accessible_encounter_frac": encounter_frac,
        "steric_clash_frac": clash_frac,
        "free_solvent_frac": free_frac,
        "mean_encounter_energy_kcal": mean_e,
        "rt_capture_efficiency": capture_eff,
        "gpu_query_ms": float(got.get("query_ms", 0.0)),
    }
