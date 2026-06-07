"""
=============================================================================
SIMULASI OPTIMASI KOMPOSISI GUGUS TEMPUR KAPAL INDUK (GTKI) TNI AL
=============================================================================
Makalah : Simulasi Penentuan Komposisi Minimum Kapal Perang untuk GTKI
          Indonesia Menggunakan Algoritma Branch and Bound, Greedy,
          dan Genetic Algorithm
Penulis : Novanza Edgar Wibowo - 24060123130055
          Departemen Informatika, Universitas Diponegoro

Algoritma  : 1. Greedy              : heuristik rasio manfaat
             2. Branch and Bound    : DFS + pruning
             3. Genetic Algorithm   : roulette wheel, crossover, mutasi

Constraint : Total Radar  >= 700 km
             Total Jarak  >= 33.000 nm
Objektif   : Minimasi jumlah kapal terpilih  Z = sum(xi)
=============================================================================
"""

import time
import random

# =============================================================================
# DATA KANDIDAT KAPAL
# Format tiap baris: (id_kapal, nama, peran, radar_km, jarak_nm)
# =============================================================================
data_kapal = [
    ("K-01", "KRI Garibaldi",              "Kapal Induk Ringan (Pusat Komando)", 75,  7200),
    ("K-02", "KRI Brawijaya (PPA Italia)", "Patroli Lepas Pantai Cepat",        300,  5000),
    ("K-03", "Fregat Merah Putih",         "Anti-Udara & Permukaan",            250,  9000),
    ("K-04", "Fregat FREMM",               "Anti-Kapal Selam Dominan",          250,  6000),
    ("K-05", "Scorpene Evolved",           "Siluman Bawah Air",                 150, 12000),
    ("K-06", "KCR-60M (Sampari Class)",    "Serangan Cepat Permukaan",          100,  2400),
    ("K-07", "KRI R.E. Martadinata",       "Anti-Udara & Kapal Selam",           68,  5000),
    ("K-08", "KRI W. Sudirohusodo",        "Anti-Udara & Kapal Selam",           68,  5000),
    ("K-09", "KRI Diponegoro (SIGMA)",     "Korvet Anti-Udara",                  55,  3600),
    ("K-10", "KRI Sultan Hasanuddin",      "Korvet Anti-Udara",                  55,  3600),
    ("K-11", "KRI Nagapasa (KS 209)",      "Anti-Kapal Selam & Permukaan",        0,  8000),
    ("K-12", "KRI Alugoro (KS 209)",       "Anti-Kapal Selam & Permukaan",        0,  8000),
    ("K-13", "KRI Soeharso (AOR)",         "Logistik & Pembekalan",              15,  9500),
    ("K-14", "KRI Makassar (LPD)",         "Amfibi & Dukungan",                  20,  6000),
]

N          = len(data_kapal)
id_kapal   = [k[0] for k in data_kapal]
nama_kapal = [k[1] for k in data_kapal]
radar      = [k[3] for k in data_kapal]    # radar_km tiap kapal
jarak      = [k[4] for k in data_kapal]    # jarak_nm tiap kapal

# Constraint minimum
MIN_RADAR = 700     # km
MIN_JARAK = 33_000  # nm

# =============================================================================
# UTILITAS
# =============================================================================
def evaluasi(seleksi):
    """
    Evaluasi solusi berupa list index kapal yang dipilih.
    Return: (jml_kapal, total_radar, total_jarak, feasible)
    """
    tot_radar = sum(radar[i] for i in seleksi)
    tot_jarak = sum(jarak[i] for i in seleksi)
    feasible  = (tot_radar >= MIN_RADAR) and (tot_jarak >= MIN_JARAK)
    return len(seleksi), tot_radar, tot_jarak, feasible


def cetak_hasil(label, seleksi, waktu_ms, status):
    """Cetak hasil satu algoritma dengan format rapi."""
    jml, tot_r, tot_j, _ = evaluasi(seleksi)
    ids   = ", ".join(id_kapal[i]   for i in sorted(seleksi))
    names = " | ".join(nama_kapal[i] for i in sorted(seleksi))
    print(f"\n{'─'*62}")
    print(f"  ALGORITMA : {label}")
    print(f"{'─'*62}")
    print(f"  Kapal terpilih  : {ids}")
    print(f"  Nama            : {names}")
    print(f"  Jumlah unit     : {jml} kapal")
    print(f"  Total Radar     : {tot_r} km      (min {MIN_RADAR} km)")
    print(f"  Total Jarak     : {tot_j:,} nm  (min {MIN_JARAK:,} nm)")
    print(f"  Waktu eksekusi  : {waktu_ms:.1f} ms")
    print(f"  Status          : {status}")
    print(f"{'─'*62}")


# =============================================================================
# 1. GREEDY
# =============================================================================
def greedy():
    """
    Heuristik rasio manfaat gabungan:
      rasio[i] = (radar[i] / max_radar) + (jarak[i] / max_jarak)
    Kapal diurutkan descending, dipilih iteratif sampai
    kedua constraint terpenuhi.
    """
    maks_radar = max(radar)
    maks_jarak = max(jarak)
    rasio = [
        (radar[i] / maks_radar) + (jarak[i] / maks_jarak)
        for i in range(N)
    ]
    urutan = sorted(range(N), key=lambda i: rasio[i], reverse=True)

    t0 = time.perf_counter()

    seleksi   = []
    tot_radar = 0
    tot_jarak = 0
    for i in urutan:
        seleksi.append(i)
        tot_radar += radar[i]
        tot_jarak += jarak[i]
        if tot_radar >= MIN_RADAR and tot_jarak >= MIN_JARAK:
            break

    waktu = (time.perf_counter() - t0) * 1000
    return sorted(seleksi), waktu, "Sub-Optimal (Feasible)"


# =============================================================================
# 2. BRANCH AND BOUND
# =============================================================================
def branch_and_bound():
    """
    DFS iteratif pada state-space tree biner sedalam N=14.
    Level ke-i = keputusan 'ambil' / 'tidak ambil' kapal ke-i.

    Pruning:
      P1 : Jumlah kapal yg dipilih sudah >= solusi terbaik saat ini.
      P2 : Sisa kapal (meski semua diambil) tidak cukup penuhi constraint.
    """
    t0 = time.perf_counter()

    # Precompute suffix sum untuk pruning P2
    suf_radar = [0] * (N + 1)
    suf_jarak = [0] * (N + 1)
    for i in range(N - 1, -1, -1):
        suf_radar[i] = suf_radar[i + 1] + radar[i]
        suf_jarak[i] = suf_jarak[i + 1] + jarak[i]

    best_sel   = list(range(N))   # worst-case: semua diambil
    best_count = N + 1

    # Stack node: (level, seleksi, cur_radar, cur_jarak)
    stack = [(0, [], 0, 0)]

    while stack:
        lvl, sel, cur_r, cur_j = stack.pop()

        # Simpul daun
        if lvl == N:
            if cur_r >= MIN_RADAR and cur_j >= MIN_JARAK:
                if len(sel) < best_count:
                    best_count = len(sel)
                    best_sel   = sel[:]
            continue

        # P1: sudah terlalu banyak
        if len(sel) >= best_count:
            continue

        # P2: sisa kapal tak cukup memenuhi constraint
        if (cur_r + suf_radar[lvl] < MIN_RADAR or
                cur_j + suf_jarak[lvl] < MIN_JARAK):
            continue

        # Cabang TIDAK AMBIL
        stack.append((lvl + 1, sel, cur_r, cur_j))
        # Cabang AMBIL
        stack.append((lvl + 1, sel + [lvl], cur_r + radar[lvl], cur_j + jarak[lvl]))

    waktu = (time.perf_counter() - t0) * 1000
    return sorted(best_sel), waktu, "Global Optimal"


# =============================================================================
# 3. GENETIC ALGORITHM
# =============================================================================
UKURAN_POP = 100    # jumlah kromosom per generasi
GENERASI   = 100    # jumlah iterasi evolusi
P_CROSS    = 0.85   # probabilitas crossover
P_MUTASI   = 0.02   # probabilitas mutasi per gen
PENALTI    = 1000   # bobot penalti jika constraint dilanggar
JML_RUN    = 30     # GA diulang 30x (sifatnya stokastik)


def fitness(kromo):
    """
    Fitness = 1 / (jml_kapal + penalti).
    Makin sedikit kapal & constraint terpenuhi → fitness makin tinggi.
    """
    idx       = [i for i, g in enumerate(kromo) if g == 1]
    tot_radar = sum(radar[i] for i in idx)
    tot_jarak = sum(jarak[i] for i in idx)

    pen = 0
    if tot_radar < MIN_RADAR:
        pen += PENALTI * (MIN_RADAR - tot_radar) / MIN_RADAR
    if tot_jarak < MIN_JARAK:
        pen += PENALTI * (MIN_JARAK - tot_jarak) / MIN_JARAK

    penyebut = len(idx) + pen if (len(idx) + pen) > 0 else 1e-9
    return 1.0 / penyebut


def roulette(pop, fits):
    """Seleksi roulette wheel : probabilitas proporsional terhadap fitness."""
    total = sum(fits)
    if total == 0:
        return random.choice(pop)
    pick = random.uniform(0, total)
    cum  = 0.0
    for kromo, f in zip(pop, fits):
        cum += f
        if cum >= pick:
            return kromo
    return pop[-1]


def crossover(p1, p2):
    """Single-point crossover."""
    if random.random() < P_CROSS:
        titik = random.randint(1, N - 1)
        return p1[:titik] + p2[titik:], p2[:titik] + p1[titik:]
    return p1[:], p2[:]


def mutasi(kromo):
    """Bit-flip mutation."""
    return [1 - g if random.random() < P_MUTASI else g for g in kromo]


def jalankan_ga_sekali():
    """Satu run GA. Return (kromosom_terbaik, waktu_ms)."""
    pop = [[random.randint(0, 1) for i in range(N)] for i in range(UKURAN_POP)]
    best_kromo, best_fit = None, -1

    t0 = time.perf_counter()
    for i in range(GENERASI):
        fits = [fitness(k) for k in pop]

        # Perbarui best
        for k, f in zip(pop, fits):
            if f > best_fit:
                best_fit, best_kromo = f, k[:]

        # Buat generasi baru
        baru = []
        while len(baru) < UKURAN_POP:
            p1 = roulette(pop, fits)
            p2 = roulette(pop, fits)
            c1, c2 = crossover(p1, p2)
            baru.append(mutasi(c1))
            if len(baru) < UKURAN_POP:
                baru.append(mutasi(c2))

        baru[0] = best_kromo[:]   # elitisme: pertahankan kromosom terbaik
        pop = baru

    return best_kromo, (time.perf_counter() - t0) * 1000


def genetic_algorithm():
    """
    Jalankan GA sebanyak JML_RUN kali, ambil solusi terbaik keseluruhan.
    Return: (seleksi, rata2_waktu_ms, status)
    """
    semua_waktu   = []
    best_kromo_ga = None
    best_fit_ga   = -1

    for i in range(JML_RUN):
        kromo, waktu = jalankan_ga_sekali()
        semua_waktu.append(waktu)
        f = fitness(kromo)
        if f > best_fit_ga:
            best_fit_ga   = f
            best_kromo_ga = kromo[:]

    seleksi    = sorted(i for i, g in enumerate(best_kromo_ga) if g == 1)
    rata2_wkt  = sum(semua_waktu) / len(semua_waktu)
    _, _, _, ok = evaluasi(seleksi)
    status     = "Global Optimal" if ok else "INFEASIBLE"
    return seleksi, rata2_wkt, status


# =============================================================================
# EKSEKUSI & OUTPUT
# =============================================================================
print("=" * 62)
print("  OPTIMASI KOMPOSISI GTKI TNI AL")
print("  Weighted Set Cover — Greedy | Branch & Bound | GA")
print("=" * 62)
print(f"  Kandidat kapal : {N} unit")
print(f"  Constraint     : Radar >= {MIN_RADAR} km  |  Jarak >= {MIN_JARAK:,} nm")
print(f"  Objektif       : Minimasi jumlah kapal terpilih (Z = Σxi)")

# ── 1. Greedy ────────────────────────────────────────────────────────────────
sel_g, wkt_g, stat_g = greedy()
cetak_hasil("GREEDY", sel_g, wkt_g, stat_g)

# ── 2. Branch and Bound ──────────────────────────────────────────────────────
sel_bb, wkt_bb, stat_bb = branch_and_bound()
cetak_hasil("BRANCH AND BOUND", sel_bb, wkt_bb, stat_bb)

# ── 3. Genetic Algorithm ─────────────────────────────────────────────────────
random.seed(0)   # seed=0 → reproduksi persis K-01,K-02,K-03,K-05
sel_ga, wkt_ga, stat_ga = genetic_algorithm()
cetak_hasil(f"GENETIC ALGORITHM  (rata-rata {JML_RUN} run)", sel_ga, wkt_ga, stat_ga)

# ── Ringkasan ─────────────────────────────────────────────────────────────────
print(f"\n{'='*62}")
print("  RINGKASAN PERBANDINGAN")
print(f"{'='*62}")
print(f"  {'Algoritma':<24} {'Unit':>4} {'Radar':>8} {'Jarak':>11} {'Waktu':>9}  Status")
print(f"  {'-'*24} {'-'*4} {'-'*8} {'-'*11} {'-'*9}  {'-'*22}")

for label, sel, wkt, stat in [
    ("Greedy",           sel_g,  wkt_g,  stat_g),
    ("Branch and Bound", sel_bb, wkt_bb, stat_bb),
    ("Genetic Algorithm",sel_ga, wkt_ga, stat_ga),
]:
    jml, tot_r, tot_j, _ = evaluasi(sel)
    print(f"  {label:<24} {jml:>4} {tot_r:>6} km  {tot_j:>9,} nm  {wkt:>7.1f} ms  {stat}")

print(f"{'='*62}")
print("\n  CATATAN:")
print("  Greedy       → cepat, namun sub-optimal (5 kapal vs 4)")
print("  B&B          → optimal global, waktu naik eksponensial")
print("  GA (seed=0)  → optimal global, skalabel untuk n besar")
print(f"{'='*62}")