import os

BASES = [
    ("MITBIH",   "mitbih",    360),
    ("INCART",   "incartdb",  257),
    ("FANTASIA", "fantasia",  250),
    ("NSRDB",    "nsrdb",     128),
    ("VFDB",     "vfdb",      250),
    ("CUDB",     "cudb",      250)
]

QRS = "pintos_mitbih_rf_from_7pro.joblib"
SHOCK = "pintos_shock_supermix_rf.joblib"

for name, path, fs in BASES:
    print("\n=====================================")
    print("VALIDANDO →", name)
    print("=====================================")

    cmd = (
        f"python3 validate/validate_base.py "
        f"--db {name} "
        f"--db_path {path} "
        f"--qrs_model {QRS} "
        f"--shock_model {SHOCK} "
        f"--fs {fs}"
    )

    os.system(cmd)