"""
De los conjuntos al entrelazamiento: secuencia de simulaciones S1-S4.

S1  Modelo clasico (poblaciones con propiedades preexistentes): la desigualdad
    de Wigner por teoria de conjuntos se cumple siempre.
S2  Filtros tipo Stern-Gerlach en serie (una sola particula): el 12,5 % con
    tres filtros se reproduce con un modelo local y realista de "reinicio",
    y con la ley de Malus para luz clasica. No es una prueba de no localidad.
S3  Pares en estado singlete: Monte Carlo cuantico frente a un modelo de
    variables ocultas locales (VOL). Solo el cuantico viola Wigner (theta < 90).
S4  CHSH: cuantico alcanza 2*sqrt(2); el modelo VOL no supera 2.

Uso:  python simulaciones.py      (genera figuras/ y resultados.json)
Requiere numpy y matplotlib. Semilla fija para reproducibilidad.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 2026
rng = np.random.default_rng(SEED)
OUT = Path(__file__).resolve().parent
FIG = OUT / "figuras"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({
    # Tipografia serif compatible con el texto del manuscrito
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 8,
    "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 8.5, "legend.frameon": False,
    # Ejes y rejilla discretos
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "axes.edgecolor": "#333333", "axes.labelcolor": "#191919",
    "xtick.color": "#333333", "ytick.color": "#333333",
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.grid": False, "axes.axisbelow": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "errorbar.capsize": 2,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
})
# Azul = cuantico / forma valida; naranja = modelo local; gris = referencia
AZUL, NARANJA, GRIS, TINTA = "#257de0", "#f47230", "#8c8c8c", "#333333"
FIGSIZE = (6.4, 3.5)


def guardar(fig, nombre):
    """Guarda cada figura en PDF vectorial (para el manuscrito) y en PNG a 300 dpi."""
    fig.tight_layout()
    fig.savefig(FIG / nombre)
    fig.savefig(FIG / Path(nombre).with_suffix(".pdf"))
    plt.close(fig)


def chi2_red(obs, ee, teo):
    """Chi-cuadrado reducido de una curva simulada frente a la teoria."""
    obs, ee, teo = map(np.asarray, (obs, ee, teo))
    m = ee > 0
    return float(np.sum(((obs[m] - teo[m]) / ee[m]) ** 2) / m.sum()), int(m.sum())


def eje_angulos(ax, paso=30):
    ax.set_xlim(0, 180)
    ax.set_xticks(np.arange(0, 181, paso))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}°"))
res = {"semilla": SEED}

# ---------------------------------------------------------------- S1
# 8 tipos (L,C,M) en {+,-}^3. Cada poblacion: distribucion aleatoria de tipos
# (Dirichlet) y N estudiantes muestreados de ella.
tipos = np.array([[l, c, m] for l in (1, -1) for c in (1, -1) for m in (1, -1)])
N_EST, N_POB = 1000, 10_000
holgura, holgura_mal = [], []
for _ in range(N_POB):
    p = rng.dirichlet(np.ones(8) * rng.uniform(0.2, 3))
    cuenta = rng.multinomial(N_EST, p)
    L, C, M = (tipos[:, k] for k in range(3))
    n = lambda mask: int(cuenta[mask].sum())
    # Forma correcta (Wigner): N(L+,C-) + N(C+,M-) >= N(L+,M-)
    h = n((L == 1) & (C == -1)) + n((C == 1) & (M == -1)) - n((L == 1) & (M == -1))
    # Forma con todos los signos (+), que NO es una desigualdad valida
    h2 = n((L == 1) & (C == 1)) + n((C == 1) & (M == 1)) - n((L == 1) & (M == 1))
    holgura.append(h / N_EST)
    holgura_mal.append(h2 / N_EST)
holgura, holgura_mal = np.array(holgura), np.array(holgura_mal)
res["S1"] = {
    "poblaciones": N_POB, "estudiantes_por_poblacion": N_EST,
    "violaciones_forma_correcta": int((holgura < 0).sum()),
    "holgura_minima": float(holgura.min()),
    "violaciones_forma_todos_mas": int((holgura_mal < 0).sum()),
}
fig, ax = plt.subplots(figsize=FIGSIZE)
bordes = np.linspace(min(holgura.min(), holgura_mal.min()), max(holgura.max(), holgura_mal.max()), 61)
ax.hist(holgura_mal, bins=bordes, color=GRIS, alpha=.45, edgecolor="white", linewidth=.3,
        label=f"Todos los signos + (no válida): {res['S1']['violaciones_forma_todos_mas']:,} violaciones".replace(",", " "))
ax.hist(holgura, bins=bordes, color=AZUL, alpha=.85, edgecolor="white", linewidth=.3,
        label=f"Forma de Wigner (válida): {res['S1']['violaciones_forma_correcta']} violaciones")
ax.axvline(0, color=TINTA, lw=.9)
ax.axvspan(-0.6, 0, color=GRIS, alpha=.08, lw=0)
ax.text(-0.58, ax.get_ylim()[1] * 0.93, "Holgura < 0:\nla desigualdad\nse viola", fontsize=8.5,
        color=TINTA, va="top")
ax.set_xlim(-0.6, 1.0)
ax.set_xlabel("Holgura (fracción de la población)")
ax.set_ylabel("Poblaciones")
ax.set_title("S1 · Modelo clásico")
h, l = ax.get_legend_handles_labels()
ax.legend(h[::-1], l[::-1], loc="upper right")
guardar(fig, "fig1_S1_clasico.png")

# ---------------------------------------------------------------- S2
# Filtros en serie. Cuantico: el primer filtro deja pasar 1/2 de un haz no
# polarizado; cada filtro siguiente, cos^2(delta/2).
# Modelo local de reinicio: cada electron lleva una direccion lambda; el filtro
# a lo deja pasar con prob cos^2((lambda-a)/2) y, si pasa, fija lambda = a.
N_E = 1_000_000
def cuantico_serie(angulos, n):
    vivos = rng.random(n) < 0.5
    for a0, a1 in zip(angulos[:-1], angulos[1:]):
        vivos &= rng.random(n) < np.cos(np.radians(a1 - a0) / 2) ** 2
    return vivos.mean()
def reinicio_serie(angulos, n):
    lam = rng.uniform(0, 360, n)
    vivos = np.ones(n, bool)
    for a in angulos:
        pasa = rng.random(n) < np.cos(np.radians(lam - a) / 2) ** 2
        vivos &= pasa
        lam = np.where(pasa, a, lam)
    return vivos.mean()
dos = cuantico_serie([0, 180], N_E)
tres = cuantico_serie([0, 90, 180], N_E)
tres_reinicio = reinicio_serie([0, 90, 180], N_E)
malus = 0.5 * np.cos(np.radians(45)) ** 2 * np.cos(np.radians(45)) ** 2  # polarizadores 0,45,90
se = lambda p, n: float(np.sqrt(p * (1 - p) / n))
res["S2"] = {
    "electrones": N_E,
    "dos_filtros_0_180": float(dos),
    "tres_filtros_0_90_180_cuantico": float(tres), "ee_cuantico": se(tres, N_E),
    "tres_filtros_modelo_reinicio": float(tres_reinicio), "ee_reinicio": se(tres_reinicio, N_E),
    "malus_luz_clasica_0_45_90": float(malus), "teoria": 0.125,
}
medios = np.arange(0, 181, 10)
q = [cuantico_serie([0, m, 180], 200_000) for m in medios]
r = [reinicio_serie([0, m, 180], 200_000) for m in medios]
th = np.linspace(0, 180, 361)
teo2 = np.sin(np.radians(medios)) ** 2 / 8
ee2 = np.sqrt(teo2 * (1 - teo2) / 200_000)
res["S2"]["chi2_red_cuantico"], res["S2"]["gl"] = chi2_red(q, ee2, teo2)
res["S2"]["chi2_red_reinicio"], _ = chi2_red(r, ee2, teo2)
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.plot(th, np.sin(np.radians(th)) ** 2 / 8, color=TINTA, lw=1.2, label=r"Teoría: $\frac{1}{8}\,\mathrm{sen}^2\theta$")
ax.plot([90], [0.125], marker="D", ms=7, mfc="none", mec=TINTA, mew=1.0, ls="none",
        label=r"Ley de Malus (polarizadores 0°, 45°, 90°)")
ax.plot(medios, q, "o", color=AZUL, ms=5, mec="white", mew=.6, label="Cuántico (MC)")
ax.plot(medios, r, "x", color=NARANJA, ms=6, mew=1.4, label="Modelo local de reinicio (MC)")
ax.axhline(0, color=TINTA, lw=.8)
eje_angulos(ax)
ax.set_ylim(-0.005, 0.185)
ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.025))
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100*v:.1f}".replace(".", ",").replace(",0", "") + "\u2009%"))
ax.set_xlabel(r"Filtro intermedio $\theta$")
ax.set_ylabel("Fracción transmitida")
ax.set_title("S2 · Tres filtros en serie")
ax.legend(loc="upper center", ncol=2, columnspacing=1.2)
guardar(fig, "fig2_S2_filtros_serie.png")

# ---------------------------------------------------------------- S3
# Singlete. Alice mide en a, Bob en b, delta = b - a (direcciones de espin).
# Cuantico: P(++) = P(--) = sen^2(delta/2)/2 ; P(+-) = P(-+) = cos^2(delta/2)/2.
# VOL: lambda uniforme en el plano; A = sgn cos(lambda-a), B = -sgn cos(lambda-b).
def pares_cuanticos(a, b, n):
    d = np.radians(b - a)
    p_pp = np.sin(d / 2) ** 2 / 2
    p_mm = p_pp
    u = rng.random(n)
    A = np.where(u < p_pp, 1, np.where(u < p_pp + p_mm, -1, np.where(u < 0.5 + p_pp, 1, -1)))
    B = np.where(u < p_pp, 1, np.where(u < p_pp + p_mm, -1, np.where(u < 0.5 + p_pp, -1, 1)))
    return A, B
def pares_vol(a, b, n):
    lam = rng.uniform(0, 2 * np.pi, n)
    A = np.sign(np.cos(lam - np.radians(a)))
    B = -np.sign(np.cos(lam - np.radians(b)))
    return A, B
def p_mas_mas(gen, a, b, n):
    A, B = gen(a, b, n)
    return float(np.mean((A == 1) & (B == 1)))
def wigner(gen, theta, n):
    """W = P(L+,C+) + P(C+,M+) - P(L+,M+), con L=0, C=theta, M=2 theta.
    Cada par de orientaciones con su propia muestra de n pares."""
    pLC = p_mas_mas(gen, 0, theta, n)
    pCM = p_mas_mas(gen, theta, 2 * theta, n)
    pLM = p_mas_mas(gen, 0, 2 * theta, n)
    W = pLC + pCM - pLM
    ee = np.sqrt(sum(p * (1 - p) / n for p in (pLC, pCM, pLM)))
    return W, float(ee), (pLC, pCM, pLM)
N_P = 20_000
thetas = np.arange(0, 181, 10)
Wq = [wigner(pares_cuanticos, t, N_P) for t in thetas]
Wv = [wigner(pares_vol, t, N_P) for t in thetas]
W60q = wigner(pares_cuanticos, 60, 100_000)
W60v = wigner(pares_vol, 60, 100_000)
res["S3"] = {
    "pares_por_orientacion": N_P,
    "theta_60_cuantico": {"W": W60q[0], "ee": W60q[1], "P_LC_CM_LM": W60q[2], "pares": 100_000,
                          "z": W60q[0] / W60q[1]},
    "theta_60_VOL": {"W": W60v[0], "ee": W60v[1], "P_LC_CM_LM": W60v[2], "pares": 100_000},
    "teoria_minimo": {"theta": 60, "W": float(np.sin(np.radians(30)) ** 2 - np.sin(np.radians(60)) ** 2 / 2)},
    "VOL_min_W_barrido": float(min(w[0] for w in Wv)),
}
# Significancia frente al numero de pares (theta = 60)
tam = [50, 100, 500, 1000, 5000, 20000]
res["S3"]["significancia_vs_N"] = [
    {"pares_por_orientacion": n, "W": (w := wigner(pares_cuanticos, 60, n))[0], "ee": w[1],
     "z": (w[0] / w[1]) if w[1] > 0 else None} for n in tam]
teo3_q = np.sin(np.radians(thetas) / 2) ** 2 - np.sin(np.radians(thetas)) ** 2 / 2
# Prediccion del modelo VOL: P(++) = (1/2)(delta/180) para delta en [0,180] (probabilidad
# de que lambda caiga entre las dos rectas de corte)
pvol = lambda d: 0.5 * np.minimum(np.abs(d) % 360, 360 - np.abs(d) % 360) / 180
teo3_v = pvol(thetas) + pvol(thetas) - pvol(2 * thetas)
res["S3"]["chi2_red_cuantico"], res["S3"]["gl"] = chi2_red([w[0] for w in Wq], [w[1] for w in Wq], teo3_q)
res["S3"]["chi2_red_VOL_vs_su_prediccion"], _ = chi2_red([w[0] for w in Wv], [w[1] for w in Wv], teo3_v)
fig, ax = plt.subplots(figsize=FIGSIZE)
ax.axvspan(0, 90, color=AZUL, alpha=.06, lw=0)
ax.plot(th, pvol(th) * 2 - pvol(2 * th), color=NARANJA, lw=1.0, ls=(0, (4, 2)),
        label="Predicción del modelo VOL")
ax.plot(th, np.sin(np.radians(th) / 2) ** 2 - np.sin(np.radians(th)) ** 2 / 2, color=AZUL, lw=1.4,
        label="Teoría cuántica")
ax.errorbar(thetas, [w[0] for w in Wq], yerr=[2 * w[1] for w in Wq], fmt="o", color=AZUL, ms=4.5,
            mec="white", mew=.5, elinewidth=.9, label="Cuántico (MC, ±2 EE)")
ax.errorbar(thetas, [w[0] for w in Wv], yerr=[2 * w[1] for w in Wv], fmt="s", color=NARANJA, ms=4,
            mec="white", mew=.5, elinewidth=.9, label="Variables ocultas locales (MC, ±2 EE)")
ax.axhline(0, color=TINTA, lw=.9)
ax.text(4, -0.17, r"$W<0$: violación", fontsize=9, color=AZUL)
ax.annotate(r"mín. $W=-0{,}125$ en $\theta=60°$", xy=(60, -0.125), xytext=(100, -0.13),
            fontsize=9, color=TINTA, va="center",
            arrowprops=dict(arrowstyle="-", color=TINTA, lw=.7, shrinkB=3))
eje_angulos(ax)
ax.set_ylim(-0.2, 1.08)
ax.set_xlabel(r"Ángulo $\theta$  ($L=0,\ C=\theta,\ M=2\theta$)")
ax.set_ylabel(r"$W(\theta)$")
ax.set_title("S3 · Desigualdad de Wigner")
ax.legend(loc="upper left")
guardar(fig, "fig3_S3_wigner_singlete.png")

# ---------------------------------------------------------------- S4
def E(gen, a, b, n):
    A, B = gen(a, b, n)
    return float(np.mean(A * B)), float(np.std(A * B) / np.sqrt(n))
def chsh(gen, theta, n):
    """S = E(a,b) - E(a,b') + E(a',b) + E(a',b'), a=0, b=theta, a'=2theta, b'=3theta."""
    a, b, a2, b2 = 0, theta, 2 * theta, 3 * theta
    vals = [E(gen, a, b, n), E(gen, a, b2, n), E(gen, a2, b, n), E(gen, a2, b2, n)]
    S = vals[0][0] - vals[1][0] + vals[2][0] + vals[3][0]
    ee = float(np.sqrt(sum(v[1] ** 2 for v in vals)))
    return S, ee
th4 = np.arange(0, 181, 7.5)
Sq = [chsh(pares_cuanticos, t, N_P) for t in th4]
Sv = [chsh(pares_vol, t, N_P) for t in th4]
S45q = chsh(pares_cuanticos, 45, 100_000)
S45v = chsh(pares_vol, 45, 100_000)
res["S4"] = {
    "theta_45_cuantico": {"S": S45q[0], "ee": S45q[1], "pares_por_orientacion": 100_000},
    "theta_45_VOL": {"S": S45v[0], "ee": S45v[1], "pares_por_orientacion": 100_000},
    "teoria_maximo": float(2 * np.sqrt(2)),
    "VOL_max_abs_S_barrido": float(max(abs(s[0]) for s in Sv)),
}
teo4_q = np.cos(3 * np.radians(th4)) - 3 * np.cos(np.radians(th4))
# Modelo VOL: E(delta) = -1 + 2|delta|/180 (correlacion lineal en el angulo)
Evol = lambda d: -1 + 2 * np.minimum(np.abs(d) % 360, 360 - np.abs(d) % 360) / 180
teo4_v = Evol(th4) - Evol(3 * th4) + Evol(-th4) + Evol(th4)
res["S4"]["chi2_red_cuantico"], res["S4"]["gl"] = chi2_red([s[0] for s in Sq], [s[1] for s in Sq], teo4_q)
res["S4"]["chi2_red_VOL_vs_su_prediccion"], _ = chi2_red([s[0] for s in Sv], [s[1] for s in Sv], teo4_v)
fig, ax = plt.subplots(figsize=FIGSIZE)
tt = np.radians(th)
ax.plot(th, Evol(th) - Evol(3 * th) + Evol(-th) + Evol(th), color=NARANJA, lw=1.0, ls=(0, (4, 2)),
        label="Predicción del modelo VOL")
ax.axhspan(2, 3.2, color=AZUL, alpha=.06, lw=0)
ax.axhspan(-3.6, -2, color=AZUL, alpha=.06, lw=0)
ax.plot(th, -(3 * np.cos(tt) - np.cos(3 * tt)), color=AZUL, lw=1.4, label="Teoría cuántica")
ax.errorbar(th4, [s[0] for s in Sq], yerr=[2 * s[1] for s in Sq], fmt="o", color=AZUL, ms=4.5,
            mec="white", mew=.5, elinewidth=.9, label="Cuántico (MC, ±2 EE)")
ax.errorbar(th4, [s[0] for s in Sv], yerr=[2 * s[1] for s in Sv], fmt="s", color=NARANJA, ms=4,
            mec="white", mew=.5, elinewidth=.9, label="Variables ocultas locales (MC, ±2 EE)")
for y in (2, -2):
    ax.axhline(y, color=TINTA, lw=.8, ls=(0, (4, 3)))
ax.text(3, 2.15, r"límite local $|S|=2$", fontsize=9, color=TINTA)
ax.annotate(r"$-2\sqrt{2}$", xy=(45, -2 * np.sqrt(2)), xytext=(60, -3.2), fontsize=9.5, color=AZUL,
            va="center", arrowprops=dict(arrowstyle="-", color=AZUL, lw=.7, shrinkB=3))
eje_angulos(ax)
ax.set_ylim(-3.6, 3.2)
ax.set_xlabel(r"Ángulo $\theta$  ($a=0,\ b=\theta,\ a^{\!\prime}=2\theta,\ b^{\!\prime}=3\theta$)")
ax.set_ylabel(r"$S$ (CHSH)")
ax.set_title("S4 · Desigualdad CHSH")
ax.legend(loc="lower right", borderaxespad=0.3, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
guardar(fig, "fig4_S4_chsh.png")

# ---------------------------------------------------------------- Figuras adicionales
# Se generan despues de S1-S4 y con un generador propio (rng2), de modo que no alteran
# la secuencia aleatoria principal ni los resultados anteriores.
from matplotlib.patches import Circle, FancyBboxPatch

# Figura 5. Significancia de la violacion de Wigner (theta = 60) frente al numero de pares.
rng2 = np.random.default_rng(SEED + 1)
P60 = (0.125, 0.125, 0.375)  # P(L+,C+), P(C+,M+), P(L+,M+) cuanticas en theta = 60
def W_replicas(n, reps):
    """Replicas independientes de W con n pares por orientacion (muestreo binomial exacto)."""
    k = np.stack([rng2.binomial(n, p, reps) for p in P60]) / n
    W = k[0] + k[1] - k[2]
    ee = np.sqrt(sum(kk * (1 - kk) / n for kk in k))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(ee > 0, W / ee, np.nan)
    return W, z
Ns = np.unique(np.round(np.logspace(np.log10(20), np.log10(20_000), 25)).astype(int))
REPS = 2000
zq = [W_replicas(n, REPS)[1] for n in Ns]
z_med = np.array([np.nanmedian(z) for z in zq])
z_lo = np.array([np.nanpercentile(z, 2.5) for z in zq])
z_hi = np.array([np.nanpercentile(z, 97.5) for z in zq])
frac_signo = np.array([np.mean(W_replicas(n, REPS)[0] < 0) for n in Ns])
sig_teo = lambda n: 0.125 / np.sqrt(sum(p * (1 - p) for p in P60) / n)
n_5sigma = float((5 / 0.125) ** 2 * sum(p * (1 - p) for p in P60))
res["S3"]["replicas_significancia"] = {
    "replicas_por_N": REPS, "semilla": SEED + 1,
    "N_para_z_esperado_5": n_5sigma,
    "tabla": [{"N": int(n), "z_mediana": float(m), "z_p2.5": float(lo), "z_p97.5": float(hi),
               "fraccion_W_negativo": float(f)}
              for n, m, lo, hi, f in zip(Ns, z_med, z_lo, z_hi, frac_signo)],
}
fig, ax = plt.subplots(figsize=FIGSIZE)
nn = np.logspace(np.log10(20), np.log10(20_000), 200)
ax.fill_between(Ns, -z_hi, -z_lo, color=AZUL, alpha=.15, lw=0, label="95 % central de 2 000 réplicas")
ax.plot(Ns, -z_med, color=AZUL, lw=1.6, label="Mediana de las réplicas")
ax.plot(nn, sig_teo(nn), color=TINTA, lw=1.0, ls=(0, (4, 3)),
        label=r"Esperado: $|z| = \frac{1}{8}\sqrt{N/\Sigma p(1-p)}$")
sv = res["S3"]["significancia_vs_N"]
ax.plot([s["pares_por_orientacion"] for s in sv], [-s["z"] for s in sv], "o", color=AZUL, ms=6,
        mec="white", mew=.7, zorder=5, label="Corrida principal (semilla 2026)")
for y, txt in ((3, r"$3\sigma$"), (5, r"$5\sigma$")):
    ax.axhline(y, color=GRIS, lw=.7)
    ax.text(22, y + 0.6, txt, fontsize=8.5, color=TINTA)
ax.axhline(0, color=TINTA, lw=.8)
ax.set_xscale("log")
ax.set_xlim(20, 20_000)
ax.set_ylim(-3, 32)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
    lambda v, _: f"{v:,.0f}".replace(",", " ")))
ax.set_xlabel("Pares por orientación $N$")
ax.set_ylabel(r"Significancia $-W/\mathrm{EE}$")
ax.set_title(r"S3 · Significancia de la violación en $\theta=60°$")
ax.legend(loc="upper left")
guardar(fig, "fig5_S3_significancia.png")

# Figura 0. Diagrama de Venn de la ecuacion (1): las dos regiones que suman la holgura.
fig, ax = plt.subplots(figsize=(6.4, 3.3))
centros = {"L": (-0.55, 0.32), "C": (0.55, 0.32), "M": (0.0, -0.58)}
R = 0.95
from matplotlib.path import Path as MPath
xx, yy = np.meshgrid(np.linspace(-1.8, 1.8, 900), np.linspace(-1.8, 1.6, 850))
dentro = {k: (xx - c[0]) ** 2 + (yy - c[1]) ** 2 < R ** 2 for k, c in centros.items()}
reg1 = dentro["L"] & ~dentro["C"] & dentro["M"]      # L+ C- M+
reg2 = ~dentro["L"] & dentro["C"] & ~dentro["M"]     # L- C+ M-
img = np.zeros(xx.shape + (4,))
img[reg1] = matplotlib.colors.to_rgba(AZUL, .55)
img[reg2] = matplotlib.colors.to_rgba(NARANJA, .55)
ax.imshow(img, extent=(-1.8, 1.8, -1.8, 1.6), origin="lower", interpolation="nearest")
for k, c in centros.items():
    ax.add_patch(Circle(c, R, fill=False, ec=TINTA, lw=1.1))
ax.text(-1.45, 1.2, r"$L^{+}$", fontsize=12, ha="center")
ax.text(1.45, 1.2, r"$C^{+}$", fontsize=12, ha="center")
ax.text(-1.05, -1.3, r"$M^{+}$", fontsize=12, ha="center")
ax.annotate(r"$L^{+}C^{-}M^{+}$", xy=(-0.66, -0.2), xytext=(-1.55, -0.75), fontsize=9, ha="center",
            arrowprops=dict(arrowstyle="-", color=TINTA, lw=.7))
ax.text(1.05, 0.62, r"$L^{-}C^{+}M^{-}$", fontsize=9, ha="center", va="center")
ax.set_xlim(-1.8, 1.8); ax.set_ylim(-1.8, 1.6); ax.set_aspect("equal"); ax.axis("off")
ax.text(1.95, 0.75, "Holgura de la ec. (1)\n" r"$= N(L^{+}C^{-}M^{+}) + N(L^{-}C^{+}M^{-})$"
        "\n\nCada región es un conteo:\nla suma no puede ser negativa.",
        fontsize=9, va="top", ha="left", color=TINTA)
fig.subplots_adjust(right=0.62)
fig.savefig(FIG / "fig0_venn.png"); fig.savefig(FIG / "fig0_venn.pdf"); plt.close(fig)

# Figura de la secuencia didactica (mapa S1-S4).
pasos = [
    ("S1", "Poblaciones clásicas", "¿Puede violarse\nla desigualdad?", "No: es una\nidentidad de conteo"),
    ("S2", "Filtros en serie", "¿El 12,5 % prueba\nno localidad?", "No: lo reproduce\nun modelo local"),
    ("S3", "Pares singlete\n(Wigner)", "¿Qué modelo\nda W < 0?", "Solo el cuántico\n(59 EE)"),
    ("S4", "Pares singlete\n(CHSH)", "¿Algún modelo local\nsupera |S| = 2?", "No; el cuántico\nllega a $2\\sqrt{2}$"),
]
fig, ax = plt.subplots(figsize=(6.6, 2.9))
ax.set_xlim(0, 4); ax.set_ylim(0, 3); ax.axis("off")
for i, (s, nombre, preg, concl) in enumerate(pasos):
    x0 = i + 0.06
    color = GRIS if i < 2 else AZUL
    ax.add_patch(FancyBboxPatch((x0, 2.05), 0.88, 0.8, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=matplotlib.colors.to_rgba(color, .14), ec=color, lw=1.0))
    ax.text(x0 + 0.44, 2.62, s, ha="center", va="center", fontsize=11, weight="bold", color=TINTA)
    ax.text(x0 + 0.44, 2.3, nombre, ha="center", va="center", fontsize=8.2, color=TINTA)
    ax.text(x0 + 0.44, 1.55, preg, ha="center", va="center", fontsize=8, color=TINTA, style="italic")
    ax.text(x0 + 0.44, 0.75, concl, ha="center", va="center", fontsize=8, color=TINTA)
    if i < 3:
        ax.annotate("", xy=(i + 1.05, 2.45), xytext=(i + 0.95, 2.45),
                    arrowprops=dict(arrowstyle="-|>", color=TINTA, lw=.9))
ax.text(-0.02, 1.55, "Pregunta", rotation=90, ha="center", va="center", fontsize=8, color=GRIS)
ax.text(-0.02, 0.75, "Resultado", rotation=90, ha="center", va="center", fontsize=8, color=GRIS)
ax.plot([0.06, 1.94], [0.25, 0.25], color=GRIS, lw=1.2)
ax.plot([2.06, 3.94], [0.25, 0.25], color=AZUL, lw=1.2)
ax.text(1.0, 0.08, "Sin pares entrelazados: no prueba localidad", ha="center", fontsize=8, color=TINTA)
ax.text(3.0, 0.08, "Dos partículas separadas: no localidad", ha="center", fontsize=8, color=TINTA)
fig.savefig(FIG / "fig_secuencia.png"); fig.savefig(FIG / "fig_secuencia.pdf"); plt.close(fig)

(OUT / "resultados.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res, indent=2, ensure_ascii=False))
