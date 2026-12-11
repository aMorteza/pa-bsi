#!/usr/bin/env python3
"""Re-run only the experiments needed for the journal revision of PA-BSI.

It reuses the setup of pa_bsi.py (model, data, cost model, methods) and the cached
accuracy tables of the published run, so it never repeats the 4.5 h accuracy profiling.

Stage "optimizer" (CPU is enough, about 25 min on two cores):
  * re-runs PA-BSI and Basic-BO over the 10 seeds and BSI once, with the corrected
    incumbent handling, and compares success rate, mean best accuracy and mean
    evaluations-to-optimum against the published reliability table (T11);
  * records how many initial-design points are feasible in every run, which shows
    whether the old incumbent bug could have been triggered;
  * counts the distinct accuracy-table entries each method's queries touch, i.e. the
    network evaluations an implementation that computes accuracy on demand (with a
    cache) would need, and compares it with exhaustive search.

Stage "attack" (needs a GPU; seven attacker trainings, about 15-30 min):
  * Table III with matched operating points: for eps_bar in {2, 1, 0.5}, trains the
    reconstruction attacker and measures accuracy at the SAME split point and sigma,
    both at the analytical minimum sigma_min and at the grid value PA-BSI uses.

Usage:
    python fix_results.py --stage all                 # both stages
    python fix_results.py --stage optimizer           # CPU-only part
    python fix_results.py --stage attack              # GPU part
    python fix_results.py --smoke                     # 5-minute end-to-end check
Outputs go to --out (default results/fixes); a summary is printed and saved as JSON.
"""
import argparse, json, os, shutil, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
MARKER = "# END OF SETUP"
CACHE_FILES = ("accuracy_profile.csv", "accuracy_profile_priv.csv",
               "cache_meta_2d.json", "cache_meta_3d.json")


def load_setup(out_dir, cache_dir):
    """Copy the cached accuracy tables into out_dir and execute the setup of pa_bsi.py."""
    os.makedirs(out_dir, exist_ok=True)
    for f in CACHE_FILES:
        src = os.path.join(cache_dir, f)
        if not os.path.exists(src) and os.path.exists(os.path.join(cache_dir, "." + f)):
            src = os.path.join(cache_dir, "." + f)          # older runs used hidden names
        if not os.path.exists(src):
            sys.exit(f"[fix] missing cache file {src}. Use --cache to point at the published results.")
        shutil.copy2(src, os.path.join(out_dir, f))
    os.environ["PA_BSI_RESULTS"] = os.path.abspath(out_dir)
    os.environ["PA_BSI_REQUIRE_CACHE"] = "1"
    path = os.path.join(HERE, "pa_bsi.py")
    src = open(path).read()
    cut = src.index(MARKER)
    ns = {"__name__": "pa_bsi_setup", "__file__": path}
    t0 = time.time()
    exec(compile(src[:cut], path, "exec"), ns)
    print(f"[fix] setup done in {time.time()-t0:.0f} s")
    return ns


def table_entry(ns, r):
    """The accuracy-table entry an evaluation reads: (split point, drop bin, sigma bin)."""
    import numpy as np
    PD, PS = ns["_PD"], ns["_PS"]
    j = PD[np.argmin(np.abs(PD - np.clip(r["drop"], 0, PD[-1])))]
    s = PS[np.argmin(np.abs(PS - np.clip(r["sigma"], 0, PS[-1])))]
    return (int(r["l"]), round(float(j), 4), round(float(s), 4))


def stage_optimizer(ns, out_dir, cache_dir, seeds, max_iter):
    import numpy as np, pandas as pd
    CFG, run = ns["CFG"], ns["pa_bsi"]
    EFF_TOL = ns["EFF_TOL"]
    print("\n" + "=" * 72 + "\nSTAGE optimizer\n" + "=" * 72)

    best_ex = ns["exhaustive_priv"]()
    U_star = best_ex["U"]
    print(f"[fix] exhaustive optimum {100*U_star:.2f}% at l={best_ex['l']}, "
          f"P_t={best_ex['P_t']:.4f} W, sigma={best_ex['sigma']}")

    def first_hit(hist):
        for k, r in enumerate(hist, start=1):
            if r["feasible"] and r["U"] >= U_star - EFF_TOL:
                return k
        return None

    rows = []
    jobs = [("PA-BSI", sd, {}) for sd in seeds] + [("Basic-BO", sd, {"hybrid": False}) for sd in seeds]
    jobs.append(("BSI (sigma=0)", seeds[0], {"fixed_sigma": 0.0}))
    for name, sd, kw in jobs:
        t0 = time.time()
        best, hist, meta = run(seed=sd, max_iter=max_iter, **kw)
        init = [r for r in hist if r["phase"] == "init"]
        fh = first_hit(hist) if not name.startswith("BSI") else None
        rows.append(dict(
            method=name, seed=sd,
            best_acc_pct=(round(100*best["U"], 2) if best else None),
            split_point=(best["l"] if best else None),
            P_t=(round(best["P_t"], 4) if best else None),
            sigma=(best["sigma"] if best else None),
            n_init=len(init), n_init_feasible=sum(r["feasible"] for r in init),
            evaluations=len(hist), first_hit=fh,
            success=(fh is not None) if not name.startswith("BSI") else None,
            found_in_init=(fh is not None and fh <= len(init)) if not name.startswith("BSI") else None,
            distinct_table_entries=len({table_entry(ns, r) for r in hist}),
            seconds=round(time.time() - t0, 1)))
        r = rows[-1]
        print(f"[fix] {name:14s} seed {sd}: best {r['best_acc_pct']}% (l={r['split_point']}, "
              f"sigma={r['sigma']}), feasible init {r['n_init_feasible']}/{r['n_init']}, "
              f"first hit {fh}, {r['seconds']} s")
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(os.path.join(out_dir, "optimizer_per_seed.csv"), index=False)

    # ---- reliability summary, same definitions as the published T11 ----
    summ = []
    for name in ("PA-BSI", "Basic-BO"):
        d = per_seed[per_seed.method == name]
        hits = d.first_hit.dropna()
        summ.append(dict(Method=name, Seeds=len(d),
                         Success_pct=round(100*d.success.mean(), 1),
                         Mean_best_acc_pct=round(d.best_acc_pct.mean(), 2),
                         Mean_evals_to_opt=(round(hits.mean(), 1) if len(hits) else None),
                         Min_feasible_init=int(d.n_init_feasible.min())))
    summ = pd.DataFrame(summ)
    old_path = os.path.join(cache_dir, "T11_reliability_over_seeds.csv")
    if os.path.exists(old_path):
        old = pd.read_csv(old_path)
        old["Method"] = old["Method"].str.replace("PA-BSE", "PA-BSI")
        old = old.set_index("Method")
        for c in ("Success_pct", "Mean_best_acc_pct", "Mean_evals_to_opt"):
            summ[c + "_published"] = [old.loc[m, c] if m in old.index else None for m in summ.Method]
    summ.to_csv(os.path.join(out_dir, "reliability_check.csv"), index=False)
    print("\n" + summ.to_string(index=False))

    # ---- profiling cost: distinct table entries touched (on-demand evaluation cost) ----
    print("\n[fix] counting the accuracy-table entries each method needs ...")
    all_entries, feas_entries = set(), set()
    for l, P, s in ns["CAND3_PHYS"]:
        r = ns["evaluate_priv"](l, P, s)
        e = table_entry(ns, r); all_entries.add(e)
        if r["feasible"]:
            feas_entries.add(e)
    rs = []
    for i in range(CFG.rel_seeds_random):
        rng = np.random.default_rng(1000 + i); ent = set()
        for _ in range(CFG.init_n + CFG.max_iter):
            l, P, s = ns["CAND3_PHYS"][rng.integers(len(ns["CAND3_PHYS"]))]
            ent.add(table_entry(ns, ns["evaluate_priv"](l, P, s)))
        rs.append(len(ent))
    cost = [dict(method="Exhaustive search", queries=len(ns["CAND3_PHYS"]),
                 distinct_entries=len(all_entries),
                 note=f"{len(feas_entries)} of them belong to feasible configurations")]
    for name in ("PA-BSI", "Basic-BO"):
        d = per_seed[per_seed.method == name]
        cost.append(dict(method=name, queries=int(d.evaluations.mean()),
                         distinct_entries=round(d.distinct_table_entries.mean(), 1),
                         note=f"mean over {len(d)} seeds (min {d.distinct_table_entries.min()}, "
                              f"max {d.distinct_table_entries.max()})"))
    cost.append(dict(method="Random search", queries=CFG.init_n + CFG.max_iter,
                     distinct_entries=round(float(np.mean(rs)), 1),
                     note=f"mean over {len(rs)} seeds"))
    cost = pd.DataFrame(cost)
    cost.to_csv(os.path.join(out_dir, "profiling_cost.csv"), index=False)
    print("\n" + cost.to_string(index=False))
    return dict(exhaustive_acc_pct=round(100*U_star, 2), reliability=summ.to_dict("records"),
                profiling_cost=cost.to_dict("records"))


def stage_attack(ns, out_dir, cache_dir):
    import pandas as pd
    print("\n" + "=" * 72 + "\nSTAGE attack (Table III, matched operating points)\n" + "=" * 72)
    if str(ns["DEVICE"]) == "cpu":
        print("[fix] WARNING: no GPU visible; the attack stage will be very slow on CPU.")
    t0 = time.time()
    df = ns["table3_matched"](6)
    df.to_csv(os.path.join(out_dir, "table3_matched.csv"), index=False)
    print("\n" + df.to_string(index=False))
    # reproducibility check against the published sigma_min attacks
    old_path = os.path.join(cache_dir, "attack", "attack_vs_budget.csv")
    if os.path.exists(old_path):
        old = pd.read_csv(old_path)
        print("\n[fix] published SSIM at sigma_min (attack_vs_budget.csv):")
        print(old[["setting", "sigma", "ssim", "psnr"]].to_string(index=False))
    print("\nLaTeX rows (grid sigma, the values PA-BSI deploys):")
    for r in df.itertuples():
        if r.sigma_kind in ("none", "grid"):
            lab = "No mechanism" if r.sigma_kind == "none" else f"$\\bar\\epsilon={r.eps_bar:.1f}$"
            print(f"{lab} & {r.sigma:.3f} & {r.accuracy_pct:.2f} & {r.ssim:.3f} & {r.psnr_db:.2f} \\\\")
    print(f"[fix] attack stage took {time.time()-t0:.0f} s")
    return dict(table3=df.to_dict("records"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=("all", "optimizer", "attack"), default="all")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "fixes"))
    ap.add_argument("--cache", default=os.path.join(HERE, "results", "v18"),
                    help="folder with the published accuracy tables (default results/v18)")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny run (1 seed, 5 BO steps, small attacker) to check the pipeline")
    a = ap.parse_args()

    if a.stage == "optimizer":
        os.environ["PA_BSI_ALLOW_CPU"] = "1"      # the optimizer stage needs no GPU
    ns = load_setup(a.out, a.cache)
    CFG = ns["CFG"]
    seeds, max_iter = list(CFG.seeds), None
    if a.smoke:
        seeds, max_iter = seeds[:1], 5
        CFG.rel_seeds_random = 3
        CFG.atk_train_images, CFG.atk_test_images, CFG.atk_epochs = 64, 32, 1
        print("[fix] SMOKE RUN: numbers are not meaningful")

    summary = dict(smoke=a.smoke)
    if a.stage in ("all", "optimizer"):
        summary["optimizer"] = stage_optimizer(ns, a.out, a.cache, seeds, max_iter)
    if a.stage in ("all", "attack"):
        summary["attack"] = stage_attack(ns, a.out, a.cache)
    with open(os.path.join(a.out, "fix_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n[fix] done. Outputs in {a.out}")


if __name__ == "__main__":
    main()
