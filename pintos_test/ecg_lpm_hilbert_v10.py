import wfdb
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import hilbert

# --- CONFIG ---
DB_DIR   = "/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet/mitdb"
REC      = "108"      # solo este record
LEAD     = 0          # canal 0
VIS_DUR  = 8.0        # segundos visibles por ventana

# Ventanas donde en el test salen INCONSISTENT en el 108
WINDOWS_T_INI = [
    8.0,
    16.0,
    24.0,
    36.0,
    212.0,
]

def plot_window(record, t_ini):
    fs  = record.fs
    sig = record.p_signal[:, LEAD]

    t0 = t_ini
    t1 = t_ini + VIS_DUR

    i0 = int(t0 * fs)
    i1 = int(t1 * fs)

    segment = sig[i0:i1]
    t = np.arange(segment.size) / fs + t0

    analytic = hilbert(segment)
    env = np.abs(analytic)

    plt.figure()
    plt.title(f"Record {record.record_name} | t_ini={t_ini:.1f}s")
    plt.plot(t, segment, label="ECG")
    plt.plot(t, env, linestyle="--", label="Hilbert env")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("mV (aprox)")
    plt.legend()
    plt.grid(True)

# --- MAIN ---
if __name__ == "__main__":
    record = wfdb.rdrecord(f"{DB_DIR}/{REC}")
    print(f"Cargado record {REC} con fs={record.fs}")

    for t_ini in WINDOWS_T_INI:
        print(f"Ploteando ventana t_ini = {t_ini} s")
        plot_window(record, t_ini)

    # Muestra todas las figuras a la vez
    plt.show()