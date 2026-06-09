"""Chain the three GPU-heavy experiments sequentially to avoid GPU thrashing.
Runs gin_baseline -> agreement -> transfer, each at 200 mols x 5 seeds."""
import runpy
import sys
import time

for mod in ["Counterfactual_HDC.gin_baseline",
            "Counterfactual_HDC.agreement",
            "Counterfactual_HDC.transfer"]:
    t0 = time.time()
    print(f"\n\n########## RUNNING {mod} ##########", flush=True)
    try:
        runpy.run_module(mod, run_name="__main__")
    except Exception as e:
        print(f"!!! {mod} FAILED: {type(e).__name__}: {e}", flush=True)
        import traceback; traceback.print_exc()
    print(f"########## {mod} done in {(time.time()-t0)/60:.1f} min ##########", flush=True)

print("\n\nALL THREE GIN-HEAVY EXPERIMENTS COMPLETE", flush=True)
