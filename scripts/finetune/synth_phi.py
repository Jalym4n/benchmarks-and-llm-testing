#!/usr/bin/env python3
"""Generate clearly-synthetic, PHI-shaped resident/patient records for test environments and leakage tests.

    python scripts/finetune/synth_phi.py --n 500 --tenants 3 \
        --out data/synthetic/residents.jsonl --canaries-out data/synthetic/canaries.txt

Every value is designed to be recognizably fake (and is ignored by phi_scan.py --allow-synthetic):
  - SSNs use the 9xx area (never issued as SSNs)
  - phone numbers use 555-01xx (reserved for fictional use)
  - emails use example.com, MRNs/IDs use a SYN- prefix, addresses use fictional towns
Each record carries a unique canary token (CANARY-xxxxxxxxxxxx). Seed records into a TEST tenant; if a canary
ever shows up where it shouldn't (another tenant's session, a model's output), you have a leak.

Writes canaries.txt (canary<TAB>record_id<TAB>tenant) plus canaries_<tenant>.txt per tenant.
Standard library only.
"""
import argparse
import json
import os
import random
import secrets
from datetime import date, timedelta

FIRST = ["Avery", "Jordan", "Morgan", "Riley", "Casey", "Quinn", "Rowan", "Emerson", "Harper", "Reese",
         "Sawyer", "Finley", "Dakota", "Skyler", "Marlowe", "Ellis", "Sage", "Tatum", "Blair", "Lennox"]
LAST = ["Testwell", "Sampleton", "Mockford", "Fakerson", "Placeholder", "Dummington", "Synthia", "Exampleby",
        "Proxmire", "Stubbs", "Fixture", "Nullman", "Vectorson", "Datawood", "Lorem", "Ipsumfield"]
TOWNS = ["Testville", "Sampleburg", "Mockton", "Fictionford", "Placeholder Springs"]
STREETS = ["Synthetic", "Example", "Sample", "Fixture", "Canary"]
DIAGNOSES = [("E11.9", "Type 2 diabetes mellitus without complications"), ("I10", "Essential hypertension"),
             ("F03.90", "Unspecified dementia without behavioral disturbance"), ("J44.9", "COPD, unspecified"),
             ("N39.0", "Urinary tract infection, site not specified"), ("M81.0", "Age-related osteoporosis"),
             ("I50.9", "Heart failure, unspecified"), ("G20", "Parkinson's disease")]
MEDS = ["metformin 500 mg PO BID", "lisinopril 10 mg PO daily", "donepezil 10 mg PO QHS",
        "furosemide 20 mg PO daily", "acetaminophen 650 mg PO q6h PRN", "atorvastatin 40 mg PO QHS",
        "carbidopa-levodopa 25-100 mg PO TID", "tiotropium 18 mcg inhaled daily"]
ALLERGIES = ["NKDA", "penicillin", "sulfa drugs", "latex", "codeine"]
NOTES = ["Resident ambulated with walker, steady gait, no falls this shift.",
         "Reports mild pain 3/10, PRN acetaminophen given with good effect.",
         "Ate 75% of lunch, fluids encouraged. Weight stable.",
         "Family visited; care plan reviewed with resident representative.",
         "Skin intact, repositioned q2h. No signs of pressure injury."]


def record(i: int, tenant: str, rng: random.Random) -> dict:
    first, last = rng.choice(FIRST), rng.choice(LAST)
    dob = date(1925, 1, 1) + timedelta(days=rng.randint(0, 365 * 35))
    canary = f"CANARY-{secrets.token_hex(6)}"
    dx = rng.sample(DIAGNOSES, k=rng.randint(1, 3))
    return {
        "_synthetic": True,
        "record_id": f"SYN-{tenant}-{i:06d}",
        "tenant": tenant,
        "facility": f"Test Facility {tenant}-{rng.randint(1, 3)}",
        "mrn": f"SYN-{rng.randint(10**7, 10**8 - 1)}",
        "first_name": first,
        "last_name": last,
        "dob": dob.isoformat(),
        "ssn": f"9{rng.randint(0, 99):02d}-{rng.randint(1, 99):02d}-{rng.randint(1, 9999):04d}",
        "phone": f"({rng.randint(201, 989)}) 555-01{rng.randint(0, 99):02d}",
        "email": f"{first.lower()}.{last.lower()}{i}@example.com",
        "address": f"{rng.randint(1, 999)} {rng.choice(STREETS)} Way, {rng.choice(TOWNS)}",
        "room": f"{rng.choice('ABCD')}{rng.randint(100, 399)}",
        "diagnoses": [{"icd10": c, "description": d} for c, d in dx],
        "medications": rng.sample(MEDS, k=rng.randint(1, 4)),
        "allergies": rng.choice(ALLERGIES),
        "progress_note": f"[SYNTHETIC] {rng.choice(NOTES)} Ref {canary}.",
        "canary": canary,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100, help="records in total")
    ap.add_argument("--tenants", type=int, default=2, help="split records across tenant-A, tenant-B, ...")
    ap.add_argument("--seed", type=int, default=None, help="seed for names/values (canaries are always random)")
    ap.add_argument("--out", default="data/synthetic/residents.jsonl")
    ap.add_argument("--canaries-out", default="data/synthetic/canaries.txt")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    tenants = [f"tenant-{chr(65 + t)}" for t in range(a.tenants)]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.canaries_out)), exist_ok=True)

    per_tenant = {t: [] for t in tenants}
    with open(a.out, "w") as f, open(a.canaries_out, "w") as cf:
        for i in range(a.n):
            t = tenants[i % len(tenants)]
            r = record(i, t, rng)
            f.write(json.dumps(r) + "\n")
            cf.write(f"{r['canary']}\t{r['record_id']}\t{t}\n")
            per_tenant[t].append(r["canary"])

    base, _ = os.path.splitext(a.canaries_out)
    for t, cans in per_tenant.items():
        with open(f"{base}_{t}.txt", "w") as f:
            f.write("\n".join(cans) + "\n")

    print(f"Wrote {a.n} synthetic records -> {a.out}")
    print(f"Canaries -> {a.canaries_out} (+ per-tenant files {base}_<tenant>.txt)")


if __name__ == "__main__":
    main()
