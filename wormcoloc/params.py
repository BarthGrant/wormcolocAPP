"""Analysis parameters, kept apart from the analysis code so that the window can start
without loading the image-processing libraries."""

from __future__ import annotations

from dataclasses import asdict, dataclass

# microscope presets: the optics fields they set
MICROSCOPES = {
    "Grant lab X-Light V2, 100x/1.46 oil - GFP (470 ex / 519 em)":
        dict(na=1.46, n_immersion=1.515, ex_nm=470.0, em_nm=519.0, modality="spinning_disk",
             pinhole_um=60.0, magnification=100.0, crosstalk=0.5),
    "Grant lab X-Light V2, 100x/1.46 oil - CFP (405 ex / 440 em)":
        dict(na=1.46, n_immersion=1.515, ex_nm=405.0, em_nm=440.0, modality="spinning_disk",
             pinhole_um=60.0, magnification=100.0, crosstalk=0.5),
    "Grant lab X-Light V2, 100x/1.46 oil - red (555 ex / 595 em)":
        dict(na=1.46, n_immersion=1.515, ex_nm=555.0, em_nm=595.0, modality="spinning_disk",
             pinhole_um=60.0, magnification=100.0, crosstalk=0.5),
}
OPTICS_FIELDS = ("na", "n_immersion", "ex_nm", "em_nm", "modality", "pinhole_um",
                 "magnification", "crosstalk")


def microscope_for(values: dict) -> str:
    """The preset whose optics match ``values``, or '' (custom)."""
    for name, opt in MICROSCOPES.items():
        if all(str(values.get(k)) == str(v) or _same(values.get(k), v) for k, v in opt.items()):
            return name
    return ""


def _same(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-9
    except (TypeError, ValueError):
        return False


@dataclass
class Params:
    """Every analysis parameter, recorded verbatim into run_settings.txt.

    Two channels are measured against each other.  The optics shared by both channels
    (objective, immersion, pinholes) are kept once; excitation, emission and the session
    PSF file are kept per channel (``ex_nm`` / ``em_nm`` / ``psf_file`` for channel 1,
    ``ex2_nm`` / ``em2_nm`` / ``psf_file2`` for channel 2).  ``for_channel(k)`` returns
    the settings with channel k's optics in the plain fields, so the deconvolution code
    is the same for both."""
    # channels
    channel1: str = ""                # part of the channel name, e.g. 'GFP'
    channel2: str = ""                # e.g. 'Red'
    dapi_channel: str = ""            # part of the DAPI channel's name; "" = no granule masking
    signal_channel: str = ""          # set by for_channel(); not a user setting
    # calibration, used only when the file does not record it (0 = must be in the file)
    pixel_size_um: float = 0.0
    z_step_um: float = 0.0
    # optics shared by both channels: Grant lab X-Light V2 (60 um pinholes), 100x/1.46 oil
    na: float = 1.46
    n_immersion: float = 1.515
    modality: str = "spinning_disk"   # 'spinning_disk' or 'widefield'
    pinhole_um: float = 60.0
    magnification: float = 100.0
    crosstalk: float = 0.5            # light through neighbouring pinholes (share of the PSF)
    # channel 1 optics (default GFP: LDI 470 nm, Chroma 519/26) and channel 2 (red: 555, 595/44)
    ex_nm: float = 470.0
    em_nm: float = 519.0
    ex2_nm: float = 555.0
    em2_nm: float = 595.0
    # deconvolution
    deconvolve: bool = True
    psf_mode: str = "theoretical"     # 'session' (saved PSF files), 'theoretical', 'blind'
    psf_file: str = ""                # session PSF for channel 1
    psf_file2: str = ""               # session PSF for channel 2
    decon_iterations: int = 40
    gpu: str = "auto"                 # 'auto' (use a GPU when one works) or 'cpu'
    noise: str = "high"               # 'none', 'low', 'medium', 'high'
    reuse_deconvolutions: bool = True # keep each deconvolution in the results folder and
                                      # reuse it while the stack and settings are unchanged
    blind_review: bool = False        # review in shuffled order without condition or file names
    z_projection: str = "stack"       # what colocalization is measured on: 'stack' (every
                                      # slice, in 3-D), 'slice' (one slice, chosen for each
                                      # image), 'max' (maximum projection) or 'plane'
                                      # (single-plane images, never deconvolved)
    # gut granules (DAPI channel)
    granule_k_sigma: float = 3.0
    granule_dilate_um: float = 0.3
    granule_min_area_um2: float = 0.1
    # puncta (found in each channel, for the object-based measures and the hand-threshold
    # Manders coefficients)
    puncta_k_sigma: float = 2.5
    puncta_min_area_um2: float = 0.05
    puncta_smooth_px: float = 1.0
    background_radius_um: float = 0.0
    object_min_overlap: float = 0.0   # share of a punctum's pixels that must lie in a
                                      # punctum of the other channel (0 = any pixel)
    # colocalization
    costes_randomizations: int = 100  # Costes' significance test (0 = off)
    costes_block_px: float = 0.0      # block size for the randomization (0 = the PSF's FWHM)
    # outline: start from an automatic outline of the cell body (checked and corrected
    # by hand); structures thinner than auto_outline_width_um (neurites) are left out
    auto_outline: bool = False
    auto_outline_width_um: float = 1.6
    # outputs and re-use
    save_tifs: bool = True
    save_deconvolved_stack: bool = True   # deconvolved/<name>_<channel>_deconvolved.tif
    save_qc: bool = True
    thresholds_file: str = ""
    classifier_file: str = ""

    def to_dict(self):
        return asdict(self)

    def for_channel(self, k: int) -> "Params":
        """These settings with channel ``k``'s optics, PSF file and name in the plain
        fields (em_nm, ex_nm, psf_file, signal_channel)."""
        from dataclasses import replace
        if k == 1:
            return replace(self, signal_channel=self.channel1)
        return replace(self, ex_nm=self.ex2_nm, em_nm=self.em2_nm, psf_file=self.psf_file2,
                       signal_channel=self.channel2)

    def optics(self, pixel_um: float, z_step_um: float):
        from . import deconv as D
        return D.Optics(na=self.na, n_immersion=self.n_immersion, em_nm=self.em_nm,
                        ex_nm=self.ex_nm, pixel_um=pixel_um, z_step_um=z_step_um,
                        modality=self.modality, pinhole_um=self.pinhole_um,
                        magnification=self.magnification, crosstalk=self.crosstalk)
