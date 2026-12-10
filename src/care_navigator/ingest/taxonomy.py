"""The NUCC taxonomy corpus, plus the lay-alias layer that makes it searchable.

The official NUCC code set gives you entries like "Dermatology" and
"Psychiatry". Real users write "skin doctor" and "someone to talk to about
depression". Retrieval over the official labels alone fails on exactly the
queries that matter -- measured, not assumed: see EVALUATION.md, where the
no-alias ablation is reported.

So each entry carries an `aliases` list of lay phrasings, and the indexed
document is label + classification + specialization + aliases. The aliases are
hand-curated. That is a real maintenance cost and a real source of bias in what
the system can find, which SAFETY.md discusses.

`scripts/download_data.py` fetches the complete NUCC code set (~870 entries).
The seed below is the subset the golden evaluation set covers, so the repo is
runnable and testable with no download.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class TaxonomyEntry:
    code: str
    grouping: str
    classification: str
    specialization: str = ""
    aliases: tuple[str, ...] = field(default_factory=tuple)
    paediatric: bool = False

    @property
    def display(self) -> str:
        if self.specialization:
            return f"{self.classification} - {self.specialization}"
        return self.classification

    @property
    def document(self) -> str:
        """What gets indexed. Aliases are repeated once -- no term weighting
        games beyond that, because BM25's saturation makes repetition a blunt
        and unpredictable lever."""
        parts = [self.classification, self.specialization, self.grouping, *self.aliases]
        return " ".join(p for p in parts if p)


SEED_TAXONOMY: tuple[TaxonomyEntry, ...] = (
    # --- Primary care -----------------------------------------------------
    TaxonomyEntry("207Q00000X", "Allopathic & Osteopathic Physicians", "Family Medicine",
                  aliases=("family doctor", "general practitioner", "gp", "primary care",
                           "regular doctor", "checkup", "physical exam", "annual checkup")),
    TaxonomyEntry("207R00000X", "Allopathic & Osteopathic Physicians", "Internal Medicine",
                  aliases=("internist", "primary care", "adult medicine", "general medicine")),
    TaxonomyEntry("208000000X", "Allopathic & Osteopathic Physicians", "Pediatrics",
                  aliases=("pediatrician", "paediatrician", "kids doctor", "childrens doctor",
                           "baby doctor", "child", "children", "infant", "toddler", "well child"),
                  paediatric=True),
    TaxonomyEntry("363L00000X", "Physician Assistants & Advanced Practice Nursing Providers",
                  "Nurse Practitioner",
                  aliases=("nurse practitioner", "np", "advanced practice nurse")),
    # --- Skin -------------------------------------------------------------
    TaxonomyEntry("207N00000X", "Allopathic & Osteopathic Physicians", "Dermatology",
                  aliases=("skin doctor", "skin specialist", "rash", "acne", "eczema",
                           "psoriasis", "mole", "skin cancer screening", "dermatologist")),
    TaxonomyEntry("207ND0900X", "Allopathic & Osteopathic Physicians", "Dermatology",
                  "Pediatric Dermatology",
                  aliases=("childrens skin doctor", "kids skin doctor", "child rash",
                           "baby rash", "eczema in children", "pediatric dermatologist"),
                  paediatric=True),
    # --- Heart ------------------------------------------------------------
    TaxonomyEntry("207RC0000X", "Allopathic & Osteopathic Physicians", "Internal Medicine",
                  "Cardiovascular Disease",
                  aliases=("cardiologist", "heart doctor", "heart specialist", "chest pain",
                           "palpitations", "high blood pressure", "hypertension", "arrhythmia")),
    TaxonomyEntry("2080P0202X", "Allopathic & Osteopathic Physicians", "Pediatrics",
                  "Pediatric Cardiology",
                  aliases=("childrens heart doctor", "pediatric cardiologist", "heart murmur in child"),
                  paediatric=True),
    # --- Bones and joints -------------------------------------------------
    TaxonomyEntry("207X00000X", "Allopathic & Osteopathic Physicians", "Orthopaedic Surgery",
                  aliases=("orthopedist", "orthopaedic", "bone doctor", "joint doctor",
                           "knee pain", "shoulder pain", "back pain", "fracture", "sports injury")),
    TaxonomyEntry("2251X0800X", "Respiratory, Developmental, Rehabilitative and Restorative Service Providers",
                  "Physical Therapist", "Pediatrics",
                  aliases=("pediatric physical therapy", "childrens physio"), paediatric=True),
    TaxonomyEntry("225100000X", "Respiratory, Developmental, Rehabilitative and Restorative Service Providers",
                  "Physical Therapist",
                  aliases=("physical therapy", "physio", "physiotherapist", "rehab",
                           "mobility", "recovery after surgery")),
    TaxonomyEntry("208100000X", "Allopathic & Osteopathic Physicians", "Physical Medicine & Rehabilitation",
                  aliases=("physiatrist", "rehabilitation doctor", "chronic pain")),
    # --- Mental health ----------------------------------------------------
    TaxonomyEntry("2084P0800X", "Allopathic & Osteopathic Physicians", "Psychiatry & Neurology",
                  "Psychiatry",
                  aliases=("psychiatrist", "mental health doctor", "depression", "anxiety",
                           "bipolar", "medication for mood", "psychiatric medication")),
    TaxonomyEntry("103T00000X", "Behavioral Health & Social Service Providers", "Psychologist",
                  aliases=("psychologist", "therapist", "therapy", "counseling", "counselling",
                           "talk therapy", "someone to talk to", "cbt", "depression", "anxiety")),
    TaxonomyEntry("104100000X", "Behavioral Health & Social Service Providers", "Social Worker",
                  "Clinical",
                  aliases=("clinical social worker", "lcsw", "counselor", "therapist", "therapy")),
    TaxonomyEntry("2084P0804X", "Allopathic & Osteopathic Physicians", "Psychiatry & Neurology",
                  "Child & Adolescent Psychiatry",
                  aliases=("child psychiatrist", "teen mental health", "adolescent psychiatry",
                           "childrens mental health"), paediatric=True),
    # --- Women's health ---------------------------------------------------
    TaxonomyEntry("207V00000X", "Allopathic & Osteopathic Physicians", "Obstetrics & Gynecology",
                  aliases=("obgyn", "ob gyn", "gynecologist", "womens health", "pregnancy",
                           "prenatal", "pap smear", "birth control")),
    TaxonomyEntry("367A00000X", "Physician Assistants & Advanced Practice Nursing Providers",
                  "Advanced Practice Midwife",
                  aliases=("midwife", "nurse midwife", "home birth", "birth center")),
    # --- Eyes, ears, teeth ------------------------------------------------
    TaxonomyEntry("207W00000X", "Allopathic & Osteopathic Physicians", "Ophthalmology",
                  aliases=("eye doctor", "eye surgeon", "cataract", "glaucoma", "ophthalmologist")),
    TaxonomyEntry("152W00000X", "Eye and Vision Services Providers", "Optometrist",
                  aliases=("optometrist", "eye exam", "glasses", "contacts", "vision test")),
    TaxonomyEntry("207Y00000X", "Allopathic & Osteopathic Physicians", "Otolaryngology",
                  aliases=("ent", "ear nose and throat", "hearing", "sinus", "tonsils",
                           "otolaryngologist")),
    TaxonomyEntry("1223G0001X", "Dental Providers", "Dentist", "General Practice",
                  aliases=("dentist", "dental", "teeth", "cavity", "cleaning", "toothache")),
    TaxonomyEntry("1223P0221X", "Dental Providers", "Dentist", "Pediatric Dentistry",
                  aliases=("childrens dentist", "pediatric dentist", "kids dentist"), paediatric=True),
    # --- Other common -----------------------------------------------------
    TaxonomyEntry("207RG0100X", "Allopathic & Osteopathic Physicians", "Internal Medicine",
                  "Gastroenterology",
                  aliases=("gastroenterologist", "gi doctor", "stomach", "digestive",
                           "colonoscopy", "acid reflux", "ibs")),
    TaxonomyEntry("207RE0101X", "Allopathic & Osteopathic Physicians", "Internal Medicine",
                  "Endocrinology, Diabetes & Metabolism",
                  aliases=("endocrinologist", "diabetes doctor", "thyroid", "hormone")),
    TaxonomyEntry("207RA0401X", "Allopathic & Osteopathic Physicians", "Internal Medicine",
                  "Allergy & Immunology",
                  aliases=("allergist", "allergy doctor", "allergies", "asthma", "allergy testing")),
    TaxonomyEntry("2080I0007X", "Allopathic & Osteopathic Physicians", "Pediatrics",
                  "Pediatric Allergy/Immunology",
                  aliases=("childrens allergist", "child asthma", "pediatric allergy"), paediatric=True),
    TaxonomyEntry("207RP1001X", "Allopathic & Osteopathic Physicians", "Internal Medicine",
                  "Pulmonary Disease",
                  aliases=("pulmonologist", "lung doctor", "breathing", "copd", "asthma specialist")),
    TaxonomyEntry("207RN0300X", "Allopathic & Osteopathic Physicians", "Internal Medicine",
                  "Nephrology",
                  aliases=("nephrologist", "kidney doctor", "dialysis")),
    TaxonomyEntry("208600000X", "Allopathic & Osteopathic Physicians", "Surgery",
                  aliases=("surgeon", "general surgery", "hernia", "gallbladder")),
    TaxonomyEntry("207RX0202X", "Allopathic & Osteopathic Physicians", "Internal Medicine",
                  "Medical Oncology",
                  aliases=("oncologist", "cancer doctor", "chemotherapy", "cancer treatment")),
    TaxonomyEntry("2084N0400X", "Allopathic & Osteopathic Physicians", "Psychiatry & Neurology",
                  "Neurology",
                  aliases=("neurologist", "nerve doctor", "migraine", "seizure", "epilepsy",
                           "numbness", "memory problems")),
    TaxonomyEntry("208D00000X", "Allopathic & Osteopathic Physicians", "General Practice",
                  aliases=("general practice", "walk in", "urgent care")),
    TaxonomyEntry("261QU0200X", "Ambulatory Health Care Facilities", "Clinic/Center",
                  "Urgent Care",
                  aliases=("urgent care", "walk in clinic", "same day", "after hours")),
    TaxonomyEntry("333600000X", "Suppliers", "Pharmacy",
                  aliases=("pharmacy", "chemist", "prescription pickup", "drugstore")),
    TaxonomyEntry("225X00000X", "Respiratory, Developmental, Rehabilitative and Restorative Service Providers",
                  "Occupational Therapist",
                  aliases=("occupational therapy", "ot", "hand therapy", "daily living skills")),
    TaxonomyEntry("235Z00000X", "Speech, Language and Hearing Service Providers",
                  "Speech-Language Pathologist",
                  aliases=("speech therapist", "speech therapy", "slp", "stutter", "language delay")),
    TaxonomyEntry("111N00000X", "Chiropractic Providers", "Chiropractor",
                  aliases=("chiropractor", "chiro", "spinal adjustment", "back adjustment")),
    TaxonomyEntry("133V00000X", "Dietary & Nutritional Service Providers", "Registered Dietitian",
                  aliases=("dietitian", "nutritionist", "diet", "nutrition counseling")),
    TaxonomyEntry("213E00000X", "Podiatric Medicine & Surgery Service Providers", "Podiatrist",
                  aliases=("podiatrist", "foot doctor", "ankle", "bunion", "plantar fasciitis")),
    TaxonomyEntry("207L00000X", "Allopathic & Osteopathic Physicians", "Anesthesiology",
                  aliases=("anesthesiologist", "anaesthetist", "pain management")),
    TaxonomyEntry("207P00000X", "Allopathic & Osteopathic Physicians", "Emergency Medicine",
                  aliases=("emergency physician", "er doctor")),
    TaxonomyEntry("2083P0901X", "Allopathic & Osteopathic Physicians", "Preventive Medicine",
                  "Public Health & General Preventive Medicine",
                  aliases=("preventive medicine", "public health")),
    TaxonomyEntry("207RI0200X", "Allopathic & Osteopathic Physicians", "Internal Medicine",
                  "Infectious Disease",
                  aliases=("infectious disease", "id doctor", "hiv care", "travel medicine")),
    TaxonomyEntry("207RR0500X", "Allopathic & Osteopathic Physicians", "Internal Medicine",
                  "Rheumatology",
                  aliases=("rheumatologist", "arthritis", "lupus", "joint inflammation")),
    TaxonomyEntry("207U00000X", "Allopathic & Osteopathic Physicians", "Nuclear Medicine",
                  aliases=("nuclear medicine",)),
    TaxonomyEntry("2085R0202X", "Allopathic & Osteopathic Physicians", "Radiology",
                  "Diagnostic Radiology",
                  aliases=("radiologist", "imaging", "mri", "ct scan", "x ray")),
    TaxonomyEntry("367500000X", "Physician Assistants & Advanced Practice Nursing Providers",
                  "Nurse Anesthetist, Certified Registered",
                  aliases=("crna", "nurse anesthetist")),
    TaxonomyEntry("363A00000X", "Physician Assistants & Advanced Practice Nursing Providers",
                  "Physician Assistant",
                  aliases=("physician assistant", "pa", "pa-c")),
    TaxonomyEntry("251G00000X", "Agencies", "Hospice Care, Community Based",
                  aliases=("hospice", "end of life care", "palliative")),
    TaxonomyEntry("251E00000X", "Agencies", "Home Health",
                  aliases=("home health", "home care", "visiting nurse")),
)


def load_taxonomy(csv_path: str | Path | None = None) -> list[TaxonomyEntry]:
    """Load the full NUCC CSV if present, otherwise fall back to the seed set.

    The full file has no alias column, so aliases from the seed set are merged
    onto matching codes. Codes present only in the CSV are indexed on their
    official label alone -- findable by clinical name, not by lay phrasing.
    That asymmetry is a known and documented limitation.
    """
    if csv_path is None:
        return list(SEED_TAXONOMY)

    path = Path(csv_path)
    if not path.exists():
        return list(SEED_TAXONOMY)

    alias_by_code = {e.code: e.aliases for e in SEED_TAXONOMY}
    paed_by_code = {e.code: e.paediatric for e in SEED_TAXONOMY}

    entries: list[TaxonomyEntry] = []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            code = (row.get("Code") or "").strip()
            if not code:
                continue
            classification = (row.get("Classification") or "").strip()
            specialization = (row.get("Specialization") or "").strip()
            entries.append(
                TaxonomyEntry(
                    code=code,
                    grouping=(row.get("Grouping") or "").strip(),
                    classification=classification,
                    specialization=specialization,
                    aliases=alias_by_code.get(code, ()),
                    paediatric=paed_by_code.get(
                        code, "pediatric" in f"{classification} {specialization}".lower()
                    ),
                )
            )
    return entries or list(SEED_TAXONOMY)


def as_documents(entries: list[TaxonomyEntry]) -> dict[str, str]:
    return {e.code: e.document for e in entries}


def by_code(entries: list[TaxonomyEntry]) -> dict[str, TaxonomyEntry]:
    return {e.code: e for e in entries}
