import json, pandas as pd
R = "results/tables/"
parts = {
 "Performances sur le test indépendant (50 points CST)": pd.read_csv(R + "final_test.csv").round(3),
 "Vérification CST des 8 candidats (2,45 GHz)": pd.read_csv(R + "verification_245.csv")[
     ["n", "W", "L", "xf", "pred_f_MHz", "cst_f_MHz", "pred_s11", "cst_s11", "s11_245", "pred_bw", "cst_bw", "ok_245"]].round(2),
 "Comparaison des baselines (test LHS de 75 points, étude préliminaire)": pd.read_csv(R + "baselines.csv").query("eval == 'test_lhs'")
     .pivot_table(index=["target", "model"], columns="train", values="MAE").round(2).reset_index(),
}
with open("results/summary.md", "w", encoding="utf-8") as f:
    for title, df in parts.items():
        f.write(f"## {title}\n\n{df.to_markdown(index=False)}\n\n")
    f.write("## Validation croisée (pool de 325 points)\n\n```json\n"
            + json.dumps(json.load(open(R + "cv_summary.json")), indent=2) + "\n```\n")
print("results/summary.md écrit")