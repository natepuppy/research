"""R26 post-hoc: regime exponents, GRPO/Dr.GRPO speed-up vs sqrt(G), and samples-to-solve G*T."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.io_utils import load_csv
R = Path(__file__).resolve().parents[1] / "results"
rows = [r for r in load_csv(R / "runs.csv") if r["eta"] == 0.05]
get = lambda n, G, p: next(r for r in rows if r["norm"] == n and r["G"] == G and r["p0"] == p)
out = []
P0 = sorted({r["p0"] for r in rows}); Gs = sorted({r["G"] for r in rows})
out.append("GRPO local exponent (hardest pair / easiest pair) by G; crossover p0*=1/(4G)")
for G in Gs:
    a = [get("grpo", G, p)["median_T"] for p in P0]
    s_h = np.log(a[1] / a[0]) / np.log(P0[1] / P0[0]); s_e = np.log(a[-1] / a[-2]) / np.log(P0[-1] / P0[-2])
    out.append(f"  G={G:2d} p0*={1/(4*G):.4f}  hard {s_h:+.3f}  easy {s_e:+.3f}")
out.append("Speed-up T_Dr/T_GRPO at each p0 (measured), with sqrt(G-1)*(G-1)/G... compare sqrt(G)")
for G in Gs:
    out.append(f"  G={G:2d} sqrtG={np.sqrt(G):5.2f}  " + " ".join(f"{p:.0e}:{get('drgrpo',G,p)['median_T']/get('grpo',G,p)['median_T']:5.2f}" for p in P0))
out.append("Samples to solve G*median_T (GRPO | Dr.GRPO), p0 = 3e-4 and 0.1")
for G in Gs:
    out.append(f"  G={G:2d}  p0=3e-4: {G*get('grpo',G,3e-4)['median_T']:>9.0f} | {G*get('drgrpo',G,3e-4)['median_T']:>9.0f}   p0=0.1: {G*get('grpo',G,0.1)['median_T']:>7.0f} | {G*get('drgrpo',G,0.1)['median_T']:>7.0f}")
out.append("Spread q90/q10 of T across prompts (GRPO | Dr) at p0=3e-4")
for G in Gs:
    g, d = get("grpo", G, 3e-4), get("drgrpo", G, 3e-4)
    out.append(f"  G={G:2d} {g['q90_T']/g['q10_T']:.2f} | {d['q90_T']/d['q10_T']:.2f}")
txt = "\n".join(out); print(txt); (R / "posthoc.txt").write_text(txt + "\n")
