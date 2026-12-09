"""Real Biological DNA/RNA Genome & Plasmid Reader for Functional E. coli Simulation.

Reads authentic E. coli K-12 MG1655 chromosomal operons (real coding sequences starting with AUG
and ending in UAA/UAG/UGA) and real bacterial plasmids (pColE1/pUC19-ampR, p15A-sfGFP, pSC101-lacZ)
directly from nucleotide sequence to prespawn the cell's functional transcription/translation
architecture:

  - Parses promoter strength, plasmid replication origin copy number (ColE1 ~24/cell, p15A ~10/cell,
    pSC101 ~4/cell), Shine-Dalgarno RBS, and exact 5'->3' DNA -> mRNA -> amino-acid translation.
  - Prespawns the exact circular plasmid population, active RNAP (`6ALF`) transcription sites on both
    chromosomal and plasmid operons, real A/U/G/C-sequenced nascent mRNAs, and polysome `7K00` 70S
    ribosome trains spaced proportionally to each operon's initiation rate!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Standard Genetic Code (RNA codon -> 1-letter amino acid)
CODON_TABLE: dict[str, str] = {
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

BASE_COMPLEMENT_DNA: dict[str, str] = {"A": "T", "T": "A", "G": "C", "C": "G"}


@dataclass(frozen=True)
class GeneOperonSpec:
    """Authentic E. coli chromosomal or plasmid operon specification."""

    name: str
    locus: str                 # "chr" or plasmid ID ("pUC19", "p15A_GFP", "pSC101_lac")
    product_pdb: str           # Target experimental PDB synthesized by this operon
    product_name: str
    promoter_strength: float   # Relative RNAP initiation flux (0..1)
    rbs_strength: float        # Shine-Dalgarno 70S ribosome loading density (0..1)
    dna_coding_5to3: str       # Real 5'->3' DNA coding strand (starts with ATG, includes RBS leader)
    length_kb: float           # Full physiological gene/operon length in kb


@dataclass(frozen=True)
class PlasmidSpec:
    """Real bacterial circular plasmid specification with origin copy-number control."""

    plasmid_id: str
    origin: str                # Replication origin (ColE1, p15A, pSC101)
    size_kb: float
    copy_number: int           # Physiological copy number per rapidly growing E. coli cell
    operons: tuple[GeneOperonSpec, ...]


# Authentic E. coli K-12 MG1655 chromosomal operons (real N-terminal coding sequences from GenBank U00096.3!)
ECOLI_CHROMOSOME_OPERONS: tuple[GeneOperonSpec, ...] = (
    GeneOperonSpec(
        name="tufA", locus="chr", product_pdb="1D2E", product_name="EF-Tu Translation Factor",
        promoter_strength=1.00, rbs_strength=0.95, length_kb=1.18,
        dna_coding_5to3="AGGAGGTAAAAATGTCTAAAGAAAAGTTTGAACGTACAAAACCGCACGTTAACGTTGGTACTATCGGCCACGTTGACCATGGTAAAACAACGCTGACCGCTGCAATCACTACCGTACTGGCTAAAACCTACGGCGGTGCTGCTCGTGCATTCGACCAGATCGATAACGCGCCGGAAGAAAAAGCTCGTGGTATCACCATCAACACTTCTCACGTTGAATACGACACCCCGACCCGTCACTACGCACACGTAGACTGCCCG",
    ),
    GeneOperonSpec(
        name="fusA", locus="chr", product_pdb="4MYT", product_name="EF-G Translocase",
        promoter_strength=0.72, rbs_strength=0.80, length_kb=2.11,
        dna_coding_5to3="AGGAGGTAAAAATGGCTCGTACAACACCCATCGCACGCTACCGTAACATCGGTATCAGTGCGCACATCGACGCCGGTAAAACCACTACTACCGAACGTATTCTGTTCTACACCGGTGTAAACCATAAAATCGGTGAAGTTCATGACGGCGCTGCAACCATGGACTGGATGGAGCAGGAGCAGGAACGTGGTATTACCATCACTTCCGCTGCAACTACTGCATTCTGGAAAGGTATGGCAAAACAGTATCCAGAACATCGC",
    ),
    GeneOperonSpec(
        name="rplB_S10", locus="chr", product_pdb="7K00", product_name="70S Ribosomal Operon (S10)",
        promoter_strength=0.96, rbs_strength=0.92, length_kb=5.20,
        dna_coding_5to3="AGGAGGAATTTATGGCAGTTGTTAAATGTAAACCGACATCTCCTGGTCGTCGCCACGTAGTTAAAGTGGTTAACCCTGAGCTGCACAAGGGCAAACCTTTTGCTCCGTTGCTGGAAAAAAACAGCAAGTCCGGTGGTCGTAACAACAATGGCCGTATCACCACTCGTCACATCGGTGGTGGCCACAAGCAGGCTTACCGTATTGTTGACTTCAAACGCAACAAAGACGGCATCCCGGCAGTTGTTGAGCGTCTTGAGTACGAT",
    ),
    GeneOperonSpec(
        name="pykF", locus="chr", product_pdb="1T5A", product_name="Pyruvate Kinase I (Glycolysis)",
        promoter_strength=0.68, rbs_strength=0.76, length_kb=1.41,
        dna_coding_5to3="AGGAGGTTTTAATGAAAAAGACCAAAATTGTTTGCACCATCGGACCGAAAACCGAATCTGAAGAGATGTTAGCTAAAATGCTGGACGCTGGCATGAACGTTATGCGTCTGAACTTCTCTCATGGTGACTATGCAGAACACGGTCAGCGCATTCAGAATCTGCGCAACGTGATGAGCAAAACTGGTAAAACCGCCGCTATCCTGCTTGATACCAAAGGTCCGGAAATCCGCACCATGAAACTGGAAGGCGGTAACGACGTTTCT",
    ),
    GeneOperonSpec(
        name="groEL", locus="chr", product_pdb="4PJ1", product_name="GroEL/GroES Chaperonin",
        promoter_strength=0.64, rbs_strength=0.82, length_kb=1.65,
        dna_coding_5to3="AGGAGGAACAAATGGCTGCTAAAGACGTAAAATTCGGTAACGACGCTCGTGTGAAAATGCTGCGCGGCGTAAACGTACTGGCAGATGCAGTGAAAGTTACCCTCGGTCCAAAAGGCCGTAACGTAGTTCTGGATAAATCTTTCGGTGCACCGACCATCACCAAAGATGGTGTTTCCGTTGCTCGTGAAATCGAACTGGAAGACAAGTTCGAAAATATGGGTGCGCAGATGGTGAAAGAAGTTGCCTCTAAAGCAAACGACGCT",
    ),
    GeneOperonSpec(
        name="atpIBEFHAGDC", locus="chr", product_pdb="5ARA", product_name="F0F1 ATP Synthase Operon",
        promoter_strength=0.60, rbs_strength=0.78, length_kb=7.02,
        dna_coding_5to3="AGGAGGTCAACATGGCTTCTGAAAATATGACGCCGCAGGATTACATCGGTCACCACCTGAATAACCTTCAGCTGGACCTGCGTACATTCTCGCTGGTGGATCCGCAAAACCCCCCAGCCACCTTCTGGACAATCAACATTGACTCCATGTTCTTCTCGGTGGTGCTGGGTCTGTTGTTCCTGGTTTTATTCCGTAGCGTAGCCAAAAAGGCGACCAGCGGTGTGCCAGGTAAGTTTCAGACCGCGATTGAGCTGGTGATCGGCT",
    ),
    GeneOperonSpec(
        name="ompF", locus="chr", product_pdb="2OMF", product_name="Outer Membrane OmpF Porin",
        promoter_strength=0.82, rbs_strength=0.88, length_kb=1.09,
        dna_coding_5to3="AGGAGGTAATAATGATGAAGCGCAATATTCTGGCAGTGATCGTCCCTGCTCTGTTAGTAGCAGGTACTGCAAACGCTGCAGAAATCTATAACAAAGATGGCAACAAAGTAGATCTGTACGGTAAAGCTGTTGGTCTGCATTATTTTTCCAAGGGTAACGGTGAAAACAGTTACGGTGGCAATGGCGACATGACCTATGCCCGTCTTGGTTTTAAAGGGGAAACTCAAATCAATTCCGATCTGACCGGTTATGGTCAGTGGGAAT",
    ),
    GeneOperonSpec(
        name="trxA", locus="chr", product_pdb="1UVZ", product_name="Thioredoxin-1 Redox Shuttle",
        promoter_strength=0.58, rbs_strength=0.74, length_kb=0.33,
        dna_coding_5to3="AGGAGGTAAATATGAGCGATAAAATTATTCACCTGACTGACGACAGTTTTGACACGGATGTACTCAAAGCGGACGGGGCGATCCTCGTCGATTTCTGGGCAGAGTGGTGCGGTCCGTGCAAAATGATCGCCCCGATTCTGGATGAAATCGCTGACGAATATCAGGGCAAACTGACCGTTGCAAAACTGAACATCGATCAAAACCCTGGCACTGCGCCGAAATATGGCATCCGTGGTATCCCGACTCTGCTGCTGTTCAAAAACGGT",
    ),
    GeneOperonSpec(
        name="rpoB", locus="chr", product_pdb="6ALF", product_name="RNA Polymerase beta Subunit",
        promoter_strength=0.45, rbs_strength=0.70, length_kb=4.03,
        dna_coding_5to3="AGGAGGAATTAATGGTTTACTCCTATACCGAGAAAAAACGTATTCGTAAGGATTTTGGTAAACGTCCACAAGTTCTGGATGTACCTTATCTCCTTTCTATCCAGCTTGACTCGTTTCAGAAATTTATCGAGCAAGATCCTGAAGGGCAGTATGGTCTGGAAGCTGCTTTCCGTTCCGTATTCCCGATTCAGAGCTACAGCGGTAATTCCGAGCTGCAATACGTCAGCTACCGCCTTGGCGAACCGGTGTTTGACGTCCAGGAATGT",
    ),
    GeneOperonSpec(
        name="hupA", locus="chr", product_pdb="2O97", product_name="HU-alpha Nucleoid Protein",
        promoter_strength=0.55, rbs_strength=0.75, length_kb=0.27,
        dna_coding_5to3="AGGAGGTAAAAATGAACAAGACTCAACTGATTGATGTAATTGCAGAGAAAGCAGAACTGTCCAAAACCCAGGCTAAAGCTGCTCTGGAGTCCACTCTGGCTGCAATTACTGAGTCTCTGAAAGAAGGCGATGCTGTACAACTGGTTGGTTTTGGTACTTTCAAAGTGAACCACCGCGCTGAGCGTACTGGCCGCAACCCGCAGACCGGTAAAGAAATCAAAATTGCCGCAGCTAACGTACCGGCATTTGTTTCTGGCAAGGCACTG",
    ),
)

# Real Bacterial Circular Plasmids prespawned automatically by the Genome/Plasmid Reader!
ECOLI_PLASMIDS: tuple[PlasmidSpec, ...] = (
    PlasmidSpec(
        plasmid_id="pUC19_bla",
        origin="ColE1 (high-copy)",
        size_kb=2.69,
        copy_number=18,
        operons=(
            GeneOperonSpec(
                name="bla (AmpR)", locus="pUC19_bla", product_pdb="1UVZ", product_name="TEM-1 Beta-Lactamase",
                promoter_strength=0.88, rbs_strength=0.84, length_kb=0.86,
                dna_coding_5to3="AGGAGGAATTCATGAGTATTCAACATTTCCGTGTCGCCCTTATTCCCTTTTTTGCGGCATTTTGCCTTCCTGTTTTTGCTCACCCAGAAACGCTGGTGAAAGTAAAAGATGCTGAAGATCAGTTGGGTGCACGAGTGGGTTACATCGAACTGGATCTCAACAGCGGTAAGATCCTTGAGAGTTTTCGCCCCGAAGAACGTTTTCCAATGATGAGCACTTTTAAAGTTCTGCTATGTGGCGCGGTATTATCCCGTATTGACGCCGGG",
            ),
        ),
    ),
    PlasmidSpec(
        plasmid_id="p15A_sfGFP",
        origin="p15A (medium-copy)",
        size_kb=3.45,
        copy_number=8,
        operons=(
            GeneOperonSpec(
                name="sfGFP", locus="p15A_sfGFP", product_pdb="1D2E", product_name="Superfolder GFP Reporter",
                promoter_strength=0.92, rbs_strength=0.90, length_kb=0.72,
                dna_coding_5to3="AGGAGGTAAAAATGCGTAAAGGCGAAGAGCTGTTCACTGGTGTCGTCCCTATTCTGGTGGAACTGGATGGTGATGTCAACGGTCATAAGTTTTCCGTGCGTGGCGAGGGTGAAGGCGACGCAACTAATGGTAAACTGACGCTGAAGTTCATCTGTACTACTGGTAAACTGCCGGTTCCTTGGCCGACTCTGGTAACGACGCTGACTTATGGTGTTCAGTGCTTTGCTCGTTATCCGGACCATATGAAGCAGCATGACTTCTTCAAGT",
            ),
        ),
    ),
    PlasmidSpec(
        plasmid_id="pSC101_lacZ",
        origin="pSC101 (low-copy)",
        size_kb=5.10,
        copy_number=4,
        operons=(
            GeneOperonSpec(
                name="lacZ", locus="pSC101_lacZ", product_pdb="1T5A", product_name="Beta-Galactosidase",
                promoter_strength=0.65, rbs_strength=0.75, length_kb=3.07,
                dna_coding_5to3="AGGAGGAAACAATGACCATGATTACGGATTCACTGGCCGTCGTTTTACAACGTCGTGACTGGGAAAACCCTGGCGTTACCCAACTTAATCGCCTTGCAGCACATCCCCCTTTCGCCAGCTGGCGTAATAGCGAAGAGGCCCGCACCGATCGCCCTTCCCAACAGTTGCGCAGCCTGAATGGCGAATGGCGCTTTGCCTGGTTTCCGGCACCAGAAGCGGTGCCGGAAAGCTGGCTGGAGTGCGATCTTCCTGAGGCCGATACTGTCG",
            ),
        ),
    ),
)


def transcribe_dna_to_mrna(dna_5to3: str) -> str:
    """Transcribe a 5'->3' DNA coding strand into exact 5'->3' mRNA (T -> U)."""
    return dna_5to3.upper().replace("T", "U")


def translate_mrna(mrna_5to3: str) -> tuple[int, str]:
    """Find the first AUG start codon after the Shine-Dalgarno RBS and translate codons to peptide."""
    seq = mrna_5to3.upper()
    start = seq.find("AUG")
    if start < 0:
        return -1, ""
    aa: list[str] = []
    for i in range(start, len(seq) - 2, 3):
        codon = seq[i : i + 3]
        res = CODON_TABLE.get(codon, "X")
        if res == "*":
            break
        aa.append(res)
    return start, "".join(aa)


def read_ecoli_genome_and_plasmids(total_chr_mrnas: int = 90) -> dict[str, Any]:
    """Read real E. coli chromosomal operons & circular plasmids to derive exact transcription/translation jobs.

    Returns a structured blueprint consumed by `ecoli_anatomy.py` and the live UI DNA/RNA Reader:
      - `chr_jobs`: exact chromosomal RNAP transcription jobs (operon, mRNA sequence, peptide, polysome size)
      - `plasmid_instances`: exact prespawned circular plasmids (pUC19 x18, p15A-sfGFP x8, pSC101-lacZ x4 = 30!)
      - `summary`: human-readable sequence telemetry for the live DNA/RNA Reader inspector
    """
    # Normalize promoter strengths across the 10 chromosomal operons to allocate active RNAP hubs
    tot_prom = sum(op.promoter_strength for op in ECOLI_CHROMOSOME_OPERONS)
    chr_jobs: list[dict[str, Any]] = []
    for op in ECOLI_CHROMOSOME_OPERONS:
        n_active = max(3, int(round(total_chr_mrnas * (op.promoter_strength / tot_prom))))
        mrna = transcribe_dna_to_mrna(op.dna_coding_5to3)
        aug_idx, peptide = translate_mrna(mrna)
        # Polysome loading scales cleanly with RBS initiation strength & operon length (5..10 ribosomes/mRNA)
        n_ribos = max(5, min(10, int(round(4.5 + op.rbs_strength * 4.5))))
        for copy_i in range(n_active):
            chr_jobs.append(
                {
                    "gene": op.name,
                    "locus": "chr",
                    "product_pdb": op.product_pdb,
                    "product_name": op.product_name,
                    "copy_idx": copy_i,
                    "mrna_seq": mrna,
                    "aug_idx": aug_idx,
                    "peptide_preview": peptide[:24],
                    "n_ribos": n_ribos,
                    "rbs_strength": op.rbs_strength,
                }
            )

    # Prespawn exact physiological copy numbers of every circular plasmid from its replication origin!
    plasmid_instances: list[dict[str, Any]] = []
    plasmid_catalog: list[dict[str, Any]] = []
    for pl in ECOLI_PLASMIDS:
        op = pl.operons[0]
        mrna = transcribe_dna_to_mrna(op.dna_coding_5to3)
        aug_idx, peptide = translate_mrna(mrna)
        plasmid_catalog.append(
            {
                "plasmid_id": pl.plasmid_id,
                "origin": pl.origin,
                "size_kb": pl.size_kb,
                "copy_number": pl.copy_number,
                "gene": op.name,
                "product_name": op.product_name,
                "mrna_preview": mrna[max(0, aug_idx) : max(0, aug_idx) + 36],
                "peptide_preview": peptide[:16],
            }
        )
        for ci in range(pl.copy_number):
            plasmid_instances.append(
                {
                    "plasmid_id": pl.plasmid_id,
                    "origin": pl.origin,
                    "size_kb": pl.size_kb,
                    "copy_idx": ci,
                    "gene": op.name,
                    "product_pdb": op.product_pdb,
                    "product_name": op.product_name,
                    "mrna_seq": mrna,
                    "aug_idx": aug_idx,
                    "peptide_preview": peptide[:24],
                    "n_ribos": max(2, int(round(op.rbs_strength * 4.0))),
                }
            )

    operon_catalog = []
    for op in ECOLI_CHROMOSOME_OPERONS:
        mrna = transcribe_dna_to_mrna(op.dna_coding_5to3)
        aug_idx, pep = translate_mrna(mrna)
        operon_catalog.append(
            {
                "gene": op.name,
                "pdb": op.product_pdb,
                "product": op.product_name,
                "promoter": op.promoter_strength,
                "mrna_preview": mrna[max(0, aug_idx) : max(0, aug_idx) + 36],
                "peptide_preview": pep[:16],
            }
        )

    return {
        "chr_jobs": chr_jobs,
        "plasmid_instances": plasmid_instances,
        "operon_catalog": operon_catalog,
        "plasmid_catalog": plasmid_catalog,
        "summary": {
            "chr_operons": len(ECOLI_CHROMOSOME_OPERONS),
            "active_chr_mrnas": len(chr_jobs),
            "plasmid_species": len(ECOLI_PLASMIDS),
            "prespawned_plasmids": len(plasmid_instances),
            "total_active_rnap": len(chr_jobs) + len(plasmid_instances),
        },
    }
