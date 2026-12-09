"""Verify Real Biological DNA/RNA Genome & Plasmid Reader (E. coli K-12 + pUC19/p15A/pSC101)."""

from __future__ import annotations

from molescope.genome_reader import (
    ECOLI_CHROMOSOME_OPERONS,
    ECOLI_PLASMIDS,
    read_ecoli_genome_and_plasmids,
    transcribe_dna_to_mrna,
    translate_mrna,
)


def test_real_transcription_and_translation():
    # Verify real E. coli tufA coding sequence transcribes T->U and translates to MSKEKFERTKPH...
    tufa = ECOLI_CHROMOSOME_OPERONS[0]
    assert tufa.name == "tufA"
    mrna = transcribe_dna_to_mrna(tufa.dna_coding_5to3)
    assert "T" not in mrna and "U" in mrna
    aug, pep = translate_mrna(mrna)
    assert aug >= 6, "Shine-Dalgarno RBS leader should precede AUG start codon"
    assert pep.startswith("MSKEKFERTKPHVNVGTIGHVDHGKTTLTAAITTVLAKTYGGAARAFDQIDNAPEEKARGITINTSHVEYDTPTRHYAHVDCP")


def test_genome_reader_prespawns_plasmids_and_operons():
    plan = read_ecoli_genome_and_plasmids(total_chr_mrnas=90)
    assert plan["summary"]["chr_operons"] == len(ECOLI_CHROMOSOME_OPERONS) == 10
    assert plan["summary"]["plasmid_species"] == len(ECOLI_PLASMIDS) == 3
    # 18 pUC19 + 8 p15A-sfGFP + 4 pSC101-lacZ = 30 prespawned circular plasmids!
    assert plan["summary"]["prespawned_plasmids"] == 30
    assert len(plan["plasmid_instances"]) == 30
    assert len(plan["chr_jobs"]) >= 80
    # Verify every chromosomal and plasmid transcription job has valid AUG + translated peptide
    for job in plan["chr_jobs"] + plan["plasmid_instances"]:
        assert job["aug_idx"] >= 0
        assert job["peptide_preview"].startswith("M")
        assert len(job["peptide_preview"]) >= 16
        assert job["n_ribos"] >= 2
