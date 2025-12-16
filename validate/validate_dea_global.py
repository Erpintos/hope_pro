import subprocess

bases = [
    "validate_mitbih.py",
    "validate_incart.py",
    "validate_nsrdb.py",
    "validate_fantasia.py",
    "validate_nstdb.py",
    "validate_edb.py",
]

print("=========== GLOBAL DEA VALIDATION ===========\n")

for b in bases:
    print(f"▶ Ejecutando {b} ...")
    subprocess.run(["python3", f"validate/{b}"])
    print()

print("=========== FIN VALIDACIÓN GLOBAL ===========")