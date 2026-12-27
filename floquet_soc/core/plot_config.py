# -*- coding: utf-8 -*-
"""Single source of truth for publication-style plotting settings.

All figures (bands, gap scans, topology plots) share these defaults: 3.5 x 3.5
inch canvas, 600 dpi, Arial with Liberation Sans fallback, inward ticks, white
background, no title, no grid, black static bands and #C62828 dressed bands.
Every figure is a single axes -- there are no panels, (a)/(b) labels or
concatenated images.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

_HEX = re.compile(r"^#[0-9A-Fa-f]{3}(?:[0-9A-Fa-f]{3})?(?:[0-9A-Fa-f]{2})?$")


def validate_color(value, key="color"):
    """Accept a named matplotlib colour or a #hex string (with location)."""
    s = str(value).strip()
    if _HEX.match(s) or s.lower() in (
            "black", "white", "red", "blue", "green", "gray", "grey",
            "orange", "purple", "brown", "cyan", "magenta", "yellow",
            "0.0", "0.25", "0.5", "0.55", "0.72", "0.75"):
        return s
    raise ValueError(
        f"{key}: invalid colour {value!r}; use a CSS name (e.g. black) "
        f"or hex colour (e.g. #C62828, optionally quoted)")


@dataclass(frozen=True)
class PlotConfig:
    """Unified plotting configuration consumed by all figure entry points."""

    emin: float | None = None
    emax: float | None = None
    width: float = 3.5
    height: float = 3.5
    fontsize: float = 14.0
    ticksize: float = 12.0
    symsize: float = 13.0
    legend_size: float = 11.0
    linewidth: float = 1.1
    framewidth: float = 1.2
    static_color: str = "black"
    effective_color: str = "#C62828"
    dpi: int = 600
    legend: bool = True
    title: bool = False
    mode: str = "overlay"
    energy_reference: str = "fermi"
    ytick_step: float | None = None
    fontfamily: str = "Arial"

    @classmethod
    def from_config(cls, cfg=None, **overrides):
        """Build from the ``plot`` block of ``floquet.in`` plus overrides."""
        block = dict((cfg or {}).get("plot") or {})
        block.update({k: v for k, v in overrides.items() if v is not None})
        family = str(block.get("fontfamily", "Arial")).strip()
        if not family:
            raise ValueError("plot_fontfamily must be a non-empty font name")
        step = block.get("ytick_step")
        vals = dict(
            emin=block.get("emin"), emax=block.get("emax"),
            width=float(block.get("width", 3.5)),
            height=float(block.get("height", 3.5)),
            fontsize=float(block.get("fontsize", 14.0)),
            ticksize=float(block.get("ticksize", 12.0)),
            symsize=float(block.get("symsize", 13.0)),
            legend_size=float(block.get("legend_size", 11.0)),
            linewidth=float(block.get("linewidth", 1.1)),
            framewidth=float(block.get("framewidth", 1.2)),
            static_color=validate_color(block.get("static_color", "black"),
                                        "plot_static_color"),
            effective_color=validate_color(
                block.get("effective_color", "#C62828"),
                "plot_effective_color"),
            dpi=int(block.get("dpi", 600)),
            legend=bool(block.get("legend", True)),
            title=bool(block.get("title", False)),
            mode=str(block.get("mode", "overlay")).lower(),
            energy_reference=str((cfg or {}).get("energy_reference", "fermi")),
            ytick_step=(float(step) if step is not None else None),
            fontfamily=family,
        )
        if vals["ytick_step"] is not None and vals["ytick_step"] <= 0:
            raise ValueError("plot_ytick_step must be positive")
        if vals["emin"] is not None and vals["emax"] is not None:
            if float(vals["emin"]) > float(vals["emax"]):
                raise ValueError("plot_emin must be <= plot_emax")
            vals["emin"] = float(vals["emin"])
            vals["emax"] = float(vals["emax"])
        return cls(**vals)

    @property
    def window(self):
        if self.emin is None or self.emax is None:
            return None
        return (float(self.emin), float(self.emax))

    def rc_overrides(self):
        """rc parameters passed to ``plotting.apply``."""
        from .. import plotting as P
        family = self.fontfamily
        stack = ([family] + [f for f in P.BASE_RC["font.sans-serif"]
                            if f.lower() != family.lower()])
        return dict(
            **{"font.family": "sans-serif", "font.sans-serif": stack},
            font_size=self.ticksize,
            axes_lw=self.framewidth,
            tick_w=self.framewidth,
            tick_s=4.5,
            tick_minor=2.5,
            label_fs=self.fontsize,
            tick_fs=self.ticksize,
            legend_fs=self.legend_size,
            savefig_dpi=self.dpi,
            axes_grid=False,
        )

    def tokens(self):
        """Layout tokens consistent with the rc overrides."""
        from .. import plotting as P
        return P.tokens("band", fig_w=self.width, fig_h=self.height,
                        dpi=self.dpi, band_lw=self.linewidth,
                        axes_lw=self.framewidth, label_fs=self.fontsize,
                        tick_fs=self.ticksize, sym_fs=self.symsize,
                        legend_fs=self.legend_size,
                        band_color=self.static_color,
                        effective_color=self.effective_color,
                        ef_color="#808080", kgrid_color="#d0d0d0",
                        kgrid_lw=0.6, kgrid_ls="-")

    @classmethod
    def from_cli(cls, cfg=None, **kw):
        return cls.from_config(cfg, **kw)

    def replaced(self, **kw):
        return replace(self, **kw)
