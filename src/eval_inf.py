"""infactory-ai/ball-tracking (CC BY-NC 4.0, Infactory; sn_build_infactory.py): single-frame top-1 by SD/HD and shot type, and the make_short pipeline (every 3rd frame, Viterbi tuned on
valid3, 1 s look-ahead, camera path) ball-in-crop per network.
Needs cands_<run>_inf.pkl (eval_h250.py --split inf) and viterbi_params in exp_mf/summary.json.
Usage: python eval_inf.py [run ...]"""
import sys, pickle, json
import numpy as np, torch
from PIL import Image
import make_short as M, sm_lib as L, sn_lib as S, exp_mf as E
from sn_build import SN
d = S.load("inf"); n = len(d["names"])
hp = E.EXP / "h250" / "hists_inf.npy"
if not hp.exists():
    ck = torch.load(M.RES / "players_sn_r18" / "best.pt", map_location="cpu"); c = ck["cfg"]
    pm = L.CropNet(c["backbone"], c["head"], c["two_frame"], pretrained=False)
    pm(L.prep(np.zeros((2, 252, 448, 3), np.uint8), None, False, "cpu")); pm.load_state_dict(ck["state"]); pm = pm.cuda().eval()
    out = []
    with torch.no_grad():
        for i in range(0, n, 32):
            ims = np.stack([np.asarray(Image.open(SN / nm).convert("RGB").resize((448, 252), Image.BILINEAR)) for nm in d["names"][i:i + 32]])
            out.append(pm(L.prep(ims, None, False, "cuda")).float().softmax(-1).cpu().numpy())
    np.save(hp, np.concatenate(out))
hists = np.load(hp)
vis = d["ball"][:, 0] >= 0; gx = (d["ball"][:, 0] + d["ball"][:, 2]) / 2; gy = (d["ball"][:, 1] + d["ball"][:, 3]) / 2
bw = (d["ball"][:, 2] - d["ball"][:, 0]) * 1920; sd = d["sd"]
sub = np.zeros(n, bool)
for s in np.unique(d["seq"]):
    i = np.flatnonzero(d["seq"] == s); sub[i[::3]] = True
summ = json.load(open(E.OUT / "summary.json"))
print(f"frames {n}, ball visible {vis.sum()} (SD {(vis & sd).sum()}, HD {(vis & ~sd).sum()}); wide-shot-like ball < 30 px: {(vis & (bw < 30)).sum()}")
print(f"{'run':18s}{'top1 HD':>9s}{'top1 SD':>9s}{'top1 <30px':>11s}{'top1 >=30px':>12s}{'| crop all':>11s}{'HD':>7s}{'SD':>7s}{'<30px':>7s}")
for run in (sys.argv[1:] or ["ball_r18", "ball_dpl_s0", "ball_h250full_s0"]):
    c = pickle.load(open(E.EXP / "h250" / f"cands_{run}_inf.pkl", "rb"))
    h1 = np.array([bool(r) and r[0][2] >= 0.05 and np.hypot(r[0][0] - gx[i], (r[0][1] - gy[i]) * .5625) <= .02 for i, r in enumerate(c)])
    ds = {k: (v[sub] if len(v) == n else v) for k, v in d.items()}; seq = ds["seq"]
    cs = S.filter_static([r[:5] for r, k in zip(c, sub) if k], seq)
    est = S.viterbi(cs, seq, **summ[run]["viterbi_params"])
    ah = S.lookahead(est, seq, 8)
    cc = np.array([L.clamp_center(v) for v in S.policy_centers(hists[sub], est[:, :2], est[:, 2], ahead=ah)])
    p = np.clip(M.camera_path(cc, seq, np.where(est[:, 2] > 0.05, 1.0, M.PATH["wmiss"]), M.PATH["lam1"], M.PATH["lam2"]), L.FRAC / 2, 1 - L.FRAC / 2)
    inc = np.abs(gx[sub] - p) <= L.FRAC / 2; v = vis[sub]; s_ = sd[sub]; w_ = bw[sub]
    f = lambda m: 100 * m.mean()
    print("   counts in-crop SD", int(inc[v & s_].sum()), "/", int((v & s_).sum()), " <30", int(inc[v & (w_ < 30)].sum()), "/", int((v & (w_ < 30)).sum()))
    print(f"{run:18s}{f(h1[vis & ~sd]):9.1f}{f(h1[vis & sd]):9.1f}{f(h1[vis & (bw < 30)]):11.1f}{f(h1[vis & (bw >= 30)]):12.1f}"
          f"{f(inc[v]):11.1f}{f(inc[v & ~s_]):7.1f}{f(inc[v & s_]):7.1f}{f(inc[v & (w_ < 30)]):7.1f}")
# baselines for the crop
ds_seq = d["seq"][sub]; v = vis[sub]
print(f"{'centre crop':18s}{'':41s}{f(np.abs(gx[sub] - 0.5)[v] <= L.FRAC / 2):11.1f}")
