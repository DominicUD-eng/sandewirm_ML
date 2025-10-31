"""
Round-Trip Efficiency Comparison Runner
---------------------------------------------------------------------------
Runs regression models for both RTE_thermal and RTE_carnot with proper
feature exclusion to ensure fair comparison:
- When predicting RTE_thermal, exclude RTE_carnot from features
- When predicting RTE_carnot, exclude RTE_thermal from features

This prevents leakage and allows true comparison of model performance.

Usage:
    python run_rte_comparison.py --seeds 50 --hpo
    python run_rte_comparison.py --seeds 25 --model svr
    python run_rte_comparison.py --seeds 25 --model all --hpo
"""
from __future__ import annotations
import argparse
from pathlib import Path

# Import the core modeling functions
from rte_thermal_model import SuperConfig, run_supermodel, run_all_models


DEFAULT_CSV = r"c:\Users\DataLab\Documents\sandewirm_ROTM\data_analysis\simulation_cleaned.csv"


def run_comparison(
    csv_path: str,
    model: str = "svr",
    seeds: int = 25,
    test_size: float = 0.2,
    split_seed: int = 42,
    scale_inputs: bool = True,
    hpo: bool = False,
    base_save_dir: str = "artifacts/rte_comparison",
):
    """
    Run models for both thermal and carnot targets with proper feature exclusion.
    """
    results = {}
    
    # 1) Predict RTE_thermal (exclude RTE_carnot from features)
    print("\n" + "="*80)
    print("PREDICTING: round_trip_efficiency_thermal")
    print("EXCLUDING: round_trip_efficiency_carnot from features")
    print("="*80)
    
    cfg_thermal = SuperConfig(
        model=model,
        seeds=seeds,
        test_size=test_size,
        split_seed=split_seed,
        scale_inputs=scale_inputs,
        hpo=hpo,
        save_dir=str(Path(base_save_dir) / "thermal"),
        target="round_trip_efficiency_thermal",
        exclude_cols=["round_trip_efficiency_carnot"],
    )
    
    if model == "all":
        results["thermal"] = run_all_models(csv_path, cfg_thermal)
    else:
        results["thermal"] = run_supermodel(csv_path, cfg_thermal)
    
    # 2) Predict RTE_carnot (exclude RTE_thermal from features)
    print("\n" + "="*80)
    print("PREDICTING: round_trip_efficiency_carnot")
    print("EXCLUDING: round_trip_efficiency_thermal from features")
    print("="*80)
    
    cfg_carnot = SuperConfig(
        model=model,
        seeds=seeds,
        test_size=test_size,
        split_seed=split_seed,
        scale_inputs=scale_inputs,
        hpo=hpo,
        save_dir=str(Path(base_save_dir) / "carnot"),
        target="round_trip_efficiency_carnot",
        exclude_cols=["round_trip_efficiency_thermal"],
    )
    
    if model == "all":
        results["carnot"] = run_all_models(csv_path, cfg_carnot)
    else:
        results["carnot"] = run_supermodel(csv_path, cfg_carnot)
    
    # 3) Print summary comparison
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)
    
    if model == "all":
        # Summary for all models
        for target_name in ["thermal", "carnot"]:
            print(f"\n{target_name.upper()} Results:")
            for model_name in ["svr", "rf", "mlp"]:
                res = results[target_name][model_name]
                print(f"  {model_name.upper():6s}: R2={res['metrics']['r2']:.4f}  MAE={res['metrics']['mae']:.6f}  RMSE={res['metrics']['rmse']:.6f}")
    else:
        # Summary for single model
        thermal_res = results["thermal"]
        carnot_res = results["carnot"]
        print(f"\nModel: {model.upper()}")
        print(f"  THERMAL: R2={thermal_res['metrics']['r2']:.4f}  MAE={thermal_res['metrics']['mae']:.6f}  RMSE={thermal_res['metrics']['rmse']:.6f}")
        print(f"  CARNOT:  R2={carnot_res['metrics']['r2']:.4f}  MAE={carnot_res['metrics']['mae']:.6f}  RMSE={carnot_res['metrics']['rmse']:.6f}")
    
    print(f"\nArtifacts saved to: {base_save_dir}/")
    return results


def main():
    p = argparse.ArgumentParser(description="RTE Thermal vs Carnot Comparison")
    p.add_argument("--csv", type=str, default=DEFAULT_CSV, help="Path to cleaned simulation CSV")
    p.add_argument("--model", type=str, default="svr", choices=["svr", "rf", "mlp", "all"], help="Model to use")
    p.add_argument("--seeds", type=int, default=25, help="Number of ensemble seeds")
    p.add_argument("--test_size", type=float, default=0.2, help="Test set fraction")
    p.add_argument("--split_seed", type=int, default=42, help="Random seed for train/test split")
    p.add_argument("--no_scale", action="store_true", help="Disable input scaling")
    p.add_argument("--hpo", action="store_true", help="Enable SVR hyperparameter optimization")
    p.add_argument("--save_dir", type=str, default="artifacts/rte_comparison", help="Base directory for artifacts")
    args = p.parse_args()
    
    run_comparison(
        csv_path=args.csv,
        model=args.model,
        seeds=args.seeds,
        test_size=args.test_size,
        split_seed=args.split_seed,
        scale_inputs=(not args.no_scale),
        hpo=args.hpo,
        base_save_dir=args.save_dir,
    )


if __name__ == "__main__":
    main()
