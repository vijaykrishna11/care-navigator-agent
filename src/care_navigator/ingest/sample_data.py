"""Synthetic fixture providers, so the repo runs with no download.

EVERY RECORD IN THIS FILE IS INVENTED. Nothing here is a real clinician, a
real practice, or a real NPI.

Two safeguards make that unmistakable rather than merely stated:

  * Fixture NPIs all begin with 9. The NPI enumeration system issues numbers
    beginning with 1 or 2, so a 9-leading NPI cannot collide with a real one.
  * Every fixture name carries an explicit marker word (Example, Sample,
    Fixture, Demo) and `imported_at` is set to the literal string "synthetic".

`is_synthetic()` checks the first rule, and the API surfaces a banner whenever
the loaded corpus contains synthetic records, so a reviewer can never mistake
demo output for directory data. Run `scripts/download_data.py` to replace these
with the real NPPES extract.

ZIP centroids below are approximate real coordinates for LA County ZIPs, used
only so that distance sorting demonstrates correctly.
"""

from __future__ import annotations

from ..schemas import PracticeLocation, Provider

SYNTHETIC_MARKER = "synthetic"


def is_synthetic(npi: str) -> bool:
    return npi.startswith("9")


# (zip, city, state, lat, lon) -- approximate centroids, LA County
ZIP_CENTROIDS: list[tuple[str, str, str, float, float]] = [
    ("90802", "Long Beach", "CA", 33.7683, -118.1956),
    ("90803", "Long Beach", "CA", 33.7592, -118.1289),
    ("90804", "Long Beach", "CA", 33.7838, -118.1428),
    ("90805", "Long Beach", "CA", 33.8631, -118.1811),
    ("90806", "Long Beach", "CA", 33.8050, -118.1859),
    ("90807", "Long Beach", "CA", 33.8286, -118.1842),
    ("90810", "Long Beach", "CA", 33.8178, -118.2256),
    ("90813", "Long Beach", "CA", 33.7836, -118.1869),
    ("90815", "Long Beach", "CA", 33.7939, -118.1106),
    ("90740", "Seal Beach", "CA", 33.7592, -118.0756),
    ("90630", "Cypress", "CA", 33.8178, -118.0397),
    ("90712", "Lakewood", "CA", 33.8508, -118.1442),
    ("90713", "Lakewood", "CA", 33.8472, -118.1119),
    ("90715", "Lakewood", "CA", 33.8403, -118.0836),
    ("90723", "Paramount", "CA", 33.8958, -118.1631),
    ("90503", "Torrance", "CA", 33.8389, -118.3550),
    ("90505", "Torrance", "CA", 33.8017, -118.3528),
    ("90717", "Lomita", "CA", 33.7925, -118.3147),
    ("90744", "Wilmington", "CA", 33.7858, -118.2639),
    ("90731", "San Pedro", "CA", 33.7361, -118.2922),
    ("90650", "Norwalk", "CA", 33.9064, -118.0825),
    ("90241", "Downey", "CA", 33.9433, -118.1306),
    ("90640", "Montebello", "CA", 34.0156, -118.1142),
    ("90022", "Los Angeles", "CA", 34.0236, -118.1572),
    ("90017", "Los Angeles", "CA", 34.0536, -118.2653),
    ("90015", "Los Angeles", "CA", 34.0397, -118.2661),
    ("90045", "Los Angeles", "CA", 33.9561, -118.3989),
    ("90291", "Venice", "CA", 33.9931, -118.4661),
    ("90405", "Santa Monica", "CA", 34.0111, -118.4747),
    ("91006", "Arcadia", "CA", 34.1297, -118.0353),
    ("91101", "Pasadena", "CA", 34.1467, -118.1392),
    ("91711", "Claremont", "CA", 34.0967, -117.7197),
    ("90001", "Los Angeles", "CA", 33.9731, -118.2487),
    ("90280", "South Gate", "CA", 33.9456, -118.2019),
]

_SURNAMES = [
    "Alvarez", "Nguyen", "Okonkwo", "Hart", "Delgado", "Rosenberg", "Park",
    "Mbeki", "Caldwell", "Ferreira", "Haddad", "Lindqvist", "Osei", "Varga",
    "Ibarra", "Whitfield", "Sandoval", "Kovacs", "Arreola", "Bhatt",
]
_GIVEN = [
    "Marisol", "Dinh", "Chidi", "Eleanor", "Rafael", "Judith", "Soo-min",
    "Thabo", "Owen", "Beatriz", "Nadia", "Annika", "Kwame", "Zoltan",
    "Camila", "Desmond", "Imelda", "Agnes", "Mateo", "Priya",
]
_ORG_FORMS = [
    "Example {} Medical Group", "Sample {} Clinic", "Fixture {} Health Partners",
    "Demo {} Care Center", "Example {} Associates",
]
_STREETS = [
    "Atlantic Ave", "Pacific Coast Hwy", "Willow St", "Spring St", "Bellflower Blvd",
    "Anaheim St", "Carson St", "Clark Ave", "Lakewood Blvd", "Cherry Ave",
]

# (taxonomy_code, display, how many fixture providers to generate)
_SPREAD: list[tuple[str, str, int]] = [
    ("207Q00000X", "Family Medicine", 14),
    ("207R00000X", "Internal Medicine", 10),
    ("208000000X", "Pediatrics", 12),
    ("207N00000X", "Dermatology", 8),
    ("207ND0900X", "Dermatology - Pediatric Dermatology", 3),
    ("207RC0000X", "Internal Medicine - Cardiovascular Disease", 7),
    ("2080P0202X", "Pediatrics - Pediatric Cardiology", 2),
    ("207X00000X", "Orthopaedic Surgery", 7),
    ("2084P0800X", "Psychiatry & Neurology - Psychiatry", 6),
    ("103T00000X", "Psychologist", 9),
    ("104100000X", "Social Worker - Clinical", 5),
    ("2084P0804X", "Psychiatry & Neurology - Child & Adolescent Psychiatry", 3),
    ("207V00000X", "Obstetrics & Gynecology", 6),
    ("207W00000X", "Ophthalmology", 4),
    ("152W00000X", "Optometrist", 6),
    ("207Y00000X", "Otolaryngology", 4),
    ("1223G0001X", "Dentist - General Practice", 10),
    ("1223P0221X", "Dentist - Pediatric Dentistry", 3),
    ("207RG0100X", "Internal Medicine - Gastroenterology", 4),
    ("207RE0101X", "Internal Medicine - Endocrinology, Diabetes & Metabolism", 3),
    ("207RA0401X", "Internal Medicine - Allergy & Immunology", 3),
    ("207RP1001X", "Internal Medicine - Pulmonary Disease", 3),
    ("225100000X", "Physical Therapist", 8),
    ("261QU0200X", "Clinic/Center - Urgent Care", 5),
    ("333600000X", "Pharmacy", 7),
    ("2084N0400X", "Psychiatry & Neurology - Neurology", 4),
    ("213E00000X", "Podiatrist", 3),
    ("111N00000X", "Chiropractor", 4),
    ("235Z00000X", "Speech-Language Pathologist", 3),
    ("363L00000X", "Nurse Practitioner", 6),
    # Every taxonomy code in the seed set gets at least one provider. Without
    # this, a perfectly-routed query for a rheumatologist came back "no providers
    # found", which reads as a statement about the real world rather than what it
    # actually is: a gap in fixture data.
    ("207RR0500X", "Internal Medicine - Rheumatology", 3),
    ("207RX0202X", "Internal Medicine - Medical Oncology", 3),
    ("207RN0300X", "Internal Medicine - Nephrology", 3),
    ("207RI0200X", "Internal Medicine - Infectious Disease", 2),
    ("2080I0007X", "Pediatrics - Pediatric Allergy/Immunology", 2),
    ("133V00000X", "Registered Dietitian", 3),
    ("225X00000X", "Occupational Therapist", 3),
    ("2251X0800X", "Physical Therapist - Pediatrics", 2),
    ("208100000X", "Physical Medicine & Rehabilitation", 3),
    ("367A00000X", "Advanced Practice Midwife", 2),
    ("363A00000X", "Physician Assistant", 4),
    ("208600000X", "Surgery", 4),
    ("208D00000X", "General Practice", 4),
    ("207P00000X", "Emergency Medicine", 2),
    ("207L00000X", "Anesthesiology", 2),
    ("367500000X", "Nurse Anesthetist, Certified Registered", 2),
    ("2085R0202X", "Radiology - Diagnostic Radiology", 3),
    ("207U00000X", "Nuclear Medicine", 1),
    ("2083P0901X", "Preventive Medicine - Public Health & General Preventive Medicine", 2),
    ("251E00000X", "Home Health", 2),
    ("251G00000X", "Hospice Care, Community Based", 2),
]


def generate(seed: int = 20261210) -> list[Provider]:
    """Deterministic fixture corpus. The seed is fixed so evals are reproducible."""
    import random

    rng = random.Random(seed)
    providers: list[Provider] = []
    counter = 0

    for code, display, how_many in _SPREAD:
        for _ in range(how_many):
            counter += 1
            npi = f"9{counter:09d}"  # 9-leading: cannot be a real NPI
            is_org = rng.random() < 0.25

            if is_org:
                name = rng.choice(_ORG_FORMS).format(display.split(" - ")[-1].split(",")[0])
                entity = "organization"
            else:
                name = f"{rng.choice(_GIVEN)} {rng.choice(_SURNAMES)}, MD (Example)"
                entity = "individual"

            n_locations = 1 if rng.random() < 0.8 else 2
            locations: list[PracticeLocation] = []
            for _ in range(n_locations):
                zip_code, city, state, lat, lon = rng.choice(ZIP_CENTROIDS)
                # Jitter inside the ZIP so distance sorting is not degenerate.
                jitter_lat = lat + rng.uniform(-0.012, 0.012)
                jitter_lon = lon + rng.uniform(-0.012, 0.012)
                precision = "rooftop" if rng.random() < 0.55 else "zip_centroid"
                locations.append(
                    PracticeLocation(
                        address_line=f"{rng.randint(100, 9899)} {rng.choice(_STREETS)}",
                        city=city, state=state, zip_code=zip_code,
                        phone=f"(562) 555-{rng.randint(1000, 9999)}",
                        latitude=round(jitter_lat if precision == "rooftop" else lat, 6),
                        longitude=round(jitter_lon if precision == "rooftop" else lon, 6),
                        geocode_precision=precision,
                    )
                )

            providers.append(
                Provider(
                    npi=npi, name=name, entity_type=entity,
                    primary_taxonomy=code, primary_taxonomy_display=display,
                    locations=locations, imported_at=SYNTHETIC_MARKER,
                )
            )

    return providers
