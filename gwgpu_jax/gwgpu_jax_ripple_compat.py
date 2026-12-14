"""Version-tolerant imports of the ripplegw waveform modules.

ripplegw 0.3.0 (July 2026) moved each waveform family into a subpackage of
``ripplegw.waveforms.cbc``; the module names and the ``gen_*`` functions inside
them are unchanged. ripplegw >= 0.1 requires jax >= 0.8.2, so any install with a
modern jax (e.g. Google Colab) gets the new layout, while the pinned
environments (jax 0.4.31) keep ripplegw 0.0.9 and the old layout.

Differences between the two (checked Dec 2026, ripplegw 0.0.9 vs 0.5.1, through
GWgpu_jaxWaveformGenerator and build_ripplegw_waveform_fn):

* IMRPhenomD: relative waveform difference 5e-7 (BBH 36+29 Msun) to 5e-6 (10+8 Msun).
* IMRPhenomXAS: same size at phi_c = 0, but the phi_c convention changed. In 0.0.9
  the waveform phase shifts by -1 x phi_c; in 0.5.1 by +2 x phi_c, as in
  IMRPhenomD and LAL. Posteriors of the other parameters are unaffected, but
  phi_c values (e.g. of an injection) are not comparable across the two versions.

Import the modules from here, never from ``ripplegw.waveforms`` directly::

    from gwgpu_jax.gwgpu_jax_ripple_compat import IMRPhenomD
    hp, hc = IMRPhenomD.gen_IMRPhenomD_hphc(f, theta, f_ref)
"""

try:  # ripplegw < 0.3: flat layout
    from ripplegw.waveforms import (
        IMRPhenomD,
        IMRPhenomXAS,
        IMRPhenomD_NRTidalv2,
        IMRPhenomPv2,
    )
except ImportError:  # ripplegw >= 0.3: families under ripplegw.waveforms.cbc
    from ripplegw.waveforms.cbc.IMRPhenomD import IMRPhenomD, IMRPhenomPv2
    from ripplegw.waveforms.cbc.IMRPhenomX import IMRPhenomXAS
    from ripplegw.waveforms.cbc.IMRPhenom_NRTidal import IMRPhenomD_NRTidalv2

__all__ = ["IMRPhenomD", "IMRPhenomXAS", "IMRPhenomD_NRTidalv2", "IMRPhenomPv2"]
