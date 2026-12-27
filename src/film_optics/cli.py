from __future__ import annotations

import argparse
from pathlib import Path

from film_optics.analytics import capture_event, get_posthog_client, log_event
from film_optics.analysis.quality import QualityTarget
from film_optics.analysis.sensitivity import compute_quality_derivatives
from film_optics.core.spectrum import compute_dan_spectrum
from film_optics.importers.dan import parse_dan
from film_optics.importers.material_dat import load_material_dat
from film_optics.importers.yaml_materials import load_legacy_materials_yaml
from film_optics.materials.optical_material import OpticalMaterial
from film_optics.optimization.local import optimize_thicknesses
from film_optics.simulation.monte_carlo import run_monte_carlo


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="film-optics",
        description="Multilayer optical thin-film coating analyzer (EN/RU)",
    )
    p.add_argument("--materials", required=True, help="Path to Material.dat or YAML materials database")
    p.add_argument("--dan", required=True, help="Path to .dan project file")
    p.add_argument("--lang", choices=("en", "ru"), default="ru", help="Output language")
    p.add_argument("--target", choices=("R", "T"), default="R", help="Target metric R or T")
    p.add_argument("--goal", type=float, default=50.0, help="Target R/T value in percent")
    p.add_argument("--optimize", action="store_true", help="Run local thickness optimization")
    p.add_argument("--mc-sigma", type=float, default=None, help="Run Monte Carlo with sigma (um)")
    p.add_argument("--mc-attempts", type=int, default=50, help="Monte Carlo attempts")
    p.add_argument("--seed", type=int, default=42, help="Random seed for Monte Carlo")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    get_posthog_client()
    materials_path = Path(args.materials)
    if materials_path.suffix.lower() in (".yaml", ".yml"):
        records = load_legacy_materials_yaml(materials_path)
    else:
        records = load_material_dat(materials_path)
    mats = {r.name: OpticalMaterial(r) for r in records}
    proj = parse_dan(Path(args.dan), mats)
    target = QualityTarget.REFLECTION if args.target == "R" else QualityTarget.TRANSMISSION

    spec = compute_dan_spectrum(proj, mats)
    derivs = compute_quality_derivatives(proj, mats, target=target, goal_percent=args.goal)

    if args.lang == "ru":
        print(f"Проект: {Path(args.dan).name} | Слоёв: {len(proj.layers)} | lambda0={proj.lambda_main} мкм")
        print(f"R ср.={spec.reflectance_pct.mean():.2f}%, T ср.={spec.transmittance_pct.mean():.2f}% | Q0={derivs.q0:.4f}")
        print(f"Неоптимальность={derivs.local_nonoptimality:.4e} | Индекс устойчивости={derivs.stability_index:.4e}")
    else:
        print(f"Project: {Path(args.dan).name} | Layers: {len(proj.layers)} | lambda0={proj.lambda_main} um")
        print(f"R avg={spec.reflectance_pct.mean():.2f}%, T avg={spec.transmittance_pct.mean():.2f}% | Q0={derivs.q0:.4f}")
        print(f"Non-optimality={derivs.local_nonoptimality:.4e} | Stability index={derivs.stability_index:.4e}")

    log_event(
        "CLI analysis completed",
        layer_count=len(proj.layers),
        target=args.target,
        optimize=bool(args.optimize),
    )
    capture_event(
        "cli_analysis_run",
        {
            "layer_count": len(proj.layers),
            "target": args.target,
            "lang": args.lang,
            "optimize": bool(args.optimize),
            "monte_carlo": args.mc_sigma is not None,
            "q0": float(derivs.q0),
        },
    )

    if args.optimize:
        opt = optimize_thicknesses(proj, mats, target=target, goal_percent=args.goal)
        label = "Оптимизация Q" if args.lang == "ru" else "Optimized Q"
        print(f"{label}: {opt.initial_quality:.4f} -> {opt.final_quality:.4f} (iter={opt.iterations})")
        log_event(
            "CLI optimization completed",
            iterations=int(opt.iterations),
            final_quality=float(opt.final_quality),
        )
        capture_event(
            "optimization_completed",
            {
                "source": "cli",
                "target": args.target,
                "layer_count": len(proj.layers),
                "initial_quality": float(opt.initial_quality),
                "final_quality": float(opt.final_quality),
                "iterations": int(opt.iterations),
            },
        )

    if args.mc_sigma is not None:
        mc = run_monte_carlo(
            proj, mats, sigma_um=args.mc_sigma, attempts=args.mc_attempts,
            target=target, goal_percent=args.goal, seed=args.seed,
        )
        print(f"Monte Carlo Q: mean={mc.q_mean:.4f}, std={mc.q_std:.4f}, range=[{mc.q_min:.4f}, {mc.q_max:.4f}]")
        capture_event(
            "monte_carlo_completed",
            {
                "source": "cli",
                "target": args.target,
                "sigma_um": float(args.mc_sigma),
                "attempts": int(args.mc_attempts),
                "q_mean": float(mc.q_mean),
                "q_std": float(mc.q_std),
            },
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
