import subprocess

SCRIPTS = [
    "validate_mitbih_lite.py",
    "validate_mitbih_pro.py",
    "validate_nstdb_lite.py",
    "validate_nstdb_pro.py",
    "validate_fantasia_lite.py",
    "validate_fantasia_pro.py",
    "validate_edb_lite.py",
    "validate_edb_pro.py",
    "validate_cse_lite.py",
    "validate_cse_pro.py",
    "validate_incart_lite.py",
    "validate_incart_pro.py",
]

def run_script(script):
    print(f"\n==============================")
    print(f"=== Ejecutando {script} ===")
    print(f"==============================")
    ret = subprocess.call(["python3", script])
    if ret != 0:
        print(f"⚠️  {script} terminó con código {ret}")

if __name__ == "__main__":
    for s in SCRIPTS:
        run_script(s)
