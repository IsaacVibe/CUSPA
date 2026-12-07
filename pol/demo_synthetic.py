"""Run the joint NPZ-to-catalogue stage with entirely synthetic inputs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from frb_pol_flux_pipeline import AnalysisConfig, analyse_fullpol_slice, prepare_calibration, write_fullpol_catalogue
from test_pol_cal import write_ideal_slice  # Same deterministic two-component injection as the RM regression.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('synthetic_demo'))
    output = parser.parse_args().output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('Choose an empty or new output directory.')
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / '20230225_0001_toa1.0s_DM0.0_B00001_fullpol.npz'
        write_ideal_slice(source)
        with np.load(source) as sliced:
            freq = sliced['freq_MHz']
        # Equal diode steps and zero cross-hand phase; no diode in the science window.
        folded = np.zeros((32, 4, len(freq)))
        folded[:, 0], folded[:, 1] = 1000, 1200
        folded[:16, :3] += 100
        noise = root / '20230225_folded.npz'
        np.savez(noise, folded_noise=folded, freq_MHz=freq, polarization_basis='AABBCRCI',
                 info_json=json.dumps({'noise_phase': 16, 'tsamp_s': .0001}))
        np.savetxt(root / 'freq.dat', np.repeat(freq, 2), fmt='%.17g')
        np.savetxt(root / 'tcal.dat', np.full(2 * len(freq), 2.0))
        # Synthetic constant gain of 12.8 K/Jy; never use these coefficients for observations.
        coeff = dict(A=0., B=.5, C=0., A_err=0., B_err=.01, C_err=0.)
        (root / 'gain.json').write_text(json.dumps({'M01': {str(f): coeff for f in range(1050, 1451, 50)}}))
        cal = prepare_calibration(noise, root / 'tcal.dat', root / 'freq.dat',
                                  source_ra='17:24:00', source_dec='+25:00:00',
                                  gain_params_path=root / 'gain.json', noise_duration_s=0.)
        run = analyse_fullpol_slice(source, calibration=cal, config=AnalysisConfig(
            detect_tdownsamp=4, detect_fdownsamp=4, rm_range=(-200, 200), rm_mc_trials=20,
            save_figures=True, save_csv=False, output_dir=output))
        write_fullpol_catalogue([run], output / 'synthetic_catalogue.csv')
        for row in run.rows:
            if row['band_method'] == 'fullband' and row['component_id'] != 'ALL':
                print(f"{row['component_id']}: RM={row['rm_rad_m2']:.2f} rad/m², peak={row['peak_flux_Jy']*1000:.2f} mJy")
        print(f'Synthetic data only. Results: {output}')


if __name__ == '__main__':
    main()
