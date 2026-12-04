#!/usr/bin/env python3 -I
"""J17 single-reference-arm coherence analysis, stage 1.

Runs the actual CoherenceCross measurement functions against the two
replayable J17 spectral originals and prints:
  - mirror/depth-sensitivity verification (certified mirror response)
  - depth calibrated reflectance (return-strength) per layer
  - attenuation trend (dB/mm) for the three-depth deep group

All inputs are read by absolute path from isolated extraction directories;
this script itself lives outside every data directory.
"""
import json
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

import numpy as np

from coherecross.archive import open_spectra
from coherecross.attenuation import (
    depth_compensated_reflectance,
    measured_material_attenuation_trend,
)
from coherecross.axial import original_depth_sensitivity

DATA = "/workspace/data/j17-loss-inputs"
PACKS = {
    "thin": f"{DATA}/J17-thin-当前实际谱.zip",
    "deep": f"{DATA}/J17-deep-当前实际谱.zip",
    "bench": f"{DATA}/native-optical-bench-standards.zip",
}
CONTROLS = {}  # workbench documented defaults (hann window, native thresholds)


def main():
    cases = {name: open_spectra(open(path, "rb").read()) for name, path in PACKS.items()}
    out = {"archives": {}, "sensitivity": {}, "reflectance": {}, "attenuation_trend": {}}

    for name, case in cases.items():
        out["archives"][name] = {
            "key": case.source.key,
            "sha256": case.source.archive_sha,
            "title": case.source.title,
            "height": case.height,
            "width": case.width,
            "recorded_offset_mm": case.source.manifest.get(
                "actual_native_reference_optical_offset_mm"
            ),
            "mirror_card_sha256": case.source.signatures[
                "calibration/independent-axial-standard-positions.json"
            ],
            "wavenumber_card_sha256": case.source.signatures[
                "calibration/original-wavenumber-sampling.json"
            ],
        }

    # Depth sensitivity / certified mirror response on each actual J17 frame.
    for name in ("thin", "deep", "bench"):
        sens = original_depth_sensitivity(cases[name], CONTROLS)
        out["sensitivity"][name] = {
            "mirror_position_file_sha256": sens["original_mirror_position_file_sha256"],
            "fitted_support_mm": sens["actual_fitted_optical_delay_support_mm"],
            "held_limit_dB": sens["maximum_physically_measured_held_response_error_dB"],
            "mirrors": [
                {
                    "station": r["native_reflection_standard_station"],
                    "id": r["physical_reflector_original_id"],
                    "role": r["original_mirror_use"],
                    "known_delay_mm": r["known_independent_reference_delay_mm"],
                    "validation": r["point_validation"],
                    "measured_center_mm": r.get("actual_center_mm"),
                    "amplitude": r.get("estimated_point_amplitude"),
                    "snr": r.get("coherent_signal_to_noise_ratio"),
                    "inside_fit_band": r.get("independent_depth_response_inside_original_fit_band"),
                    "residual_dB": r.get("observed_depth_response_deviation_dB"),
                    "accepted": r.get("depth_sensitivity_original_accepted"),
                }
                for r in sens["native_detector_depth_response_verified"]
            ],
        }

    # Depth calibrated reflectance on the two replayable J17 frames.
    for name in ("thin", "deep"):
        refl = depth_compensated_reflectance(cases[name], CONTROLS)
        out["reflectance"][name] = {
            "attenuation_card_sha256": refl["exact_independent_original_attenuation_card_sha256"],
            "mirror_reference_sha256": refl["native_camera_mirror_reference_sha256"],
            "observed_count": refl["actual_observed_attenuation_count"],
            "rows": [
                {
                    "site": r["observed_inert_attenuation_reference"],
                    "Aline": r["original_camera_Aline"],
                    "status": r["native_optical_attenuation_status"],
                    "measured_delay_mm": r.get("native_measured_optical_delay_mm"),
                    "amplitude": r.get("original_material_fringe_amplitude"),
                    "sensitivity_at_depth": r.get(
                        "sampled_instrument_sensitivity_at_measured_depth"
                    ),
                    "linear_return_relative": r.get(
                        "independently_calibrated_linear_return_relative"
                    ),
                    "loss_dB": r.get("measured_optical_attenuation_relative_dB"),
                }
                for r in refl[
                    "detector_compensated_actual_laminate_reflectance_observations"
                ]
            ],
        }

    # Three-point equal-weight depth trend on the deep frame (physical depths
    # are supplied later; here the engine fits vs measured optical delay).
    trend = measured_material_attenuation_trend(cases["deep"], CONTROLS)
    out["attenuation_trend"]["deep"] = trend

    print(json.dumps(out, ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
