"""Training overview diagram: one figure that follows a kilonova from its light curve to the classifier.

Four panels in pipeline order. Top row: (a) input light curve, (b) embedding of one token: band and
type embeddings concatenated with the numbers, then Time2Vec. Middle: (c) input sequence. Bottom:
(d) encoder block laid out right to left, the classification head and its two outputs.

The example is one kilonova of the LANL grid, same event, viewing angle and noise seed as
plot_kilonova_token_diagram.py. Panel (a) draws the noiseless light curve of every Roman band and
the detections of the three deep-tier visits. Panel (b) follows one standardized token of visit 3,
tokenised with the live _vectorize_tokens. Panels (b) to (d) follow TokenEmbedding, GlobalTokens
and the encoder of training/model.py.
"""

import json
import os
import sys

import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from plot_kilonova_examples import load_ejecta_catalog, select_simulation
from plot_kilonova_token_diagram import (
    ANGLE_INDEX,
    BAND_COLORS,
    EJECTA_PARAMETERS,
    EJECTA_RUN_TYPE,
    EJECTA_WIND,
    NOISE_SEED,
    photometry_for_angle,
)

from kilonova.config import load_paths
from kilonova.photometry.roman_noise import BASE_CADENCE_DAYS, bands_observed_at_visit, build_tier_constants
from kilonova.photometry.spectra import ALL_ROMAN_BANDS, magnitudes_for_bands
from kilonova.simulation.early_windows import (
    load_lanl_catalog_metadata,
    load_lanl_wavelength_grid,
    load_simulation_spectra,
)

REPOSITORY_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(REPOSITORY_ROOT, "training"))
from openuniverse_data import BAND_TO_INDEX, TOKEN_TYPE_TO_INDEX, _vectorize_tokens  # noqa: E402
from plot_architecture_diagram import (  # noqa: E402
    BLUE_EDGE,
    BLUE_FILL,
    GREEN_EDGE,
    GREEN_FILL,
    LINE_COLOR,
    ORANGE_EDGE,
    ORANGE_FILL,
    PANEL_EDGE,
    PANEL_FILL,
    YELLOW_EDGE,
    YELLOW_FILL,
    draw_polyline_arrow,
    draw_sum_symbol,
)

OUTPUT_PATH = os.path.join(REPOSITORY_ROOT, "data", "openuniverse", "training_diagram.pdf")
# train-split statistics paired with the live checkpoint
NORMALIZATION_PATH = os.path.join(REPOSITORY_ROOT, "data", "openuniverse", "normalization.json")

# The module constants in training/model.py are defaults that the training command line can
# override, so the checkpoint is the only record of what was trained.
CHECKPOINT_PATH = os.path.join(REPOSITORY_ROOT, "training", "checkpoints", "kilonova_transformer-soup.ckpt")
TRAINED_CHECKPOINT = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
TRAINED_HYPERPARAMETERS = TRAINED_CHECKPOINT["hyper_parameters"]
TRAINED_WEIGHTS = TRAINED_CHECKPOINT["state_dict"]
D_MODEL = TRAINED_HYPERPARAMETERS["d_model"]
D_FEEDFORWARD = TRAINED_HYPERPARAMETERS["d_feedforward"]
NUM_HEADS = TRAINED_HYPERPARAMETERS["num_heads"]
NUM_LAYERS = TRAINED_HYPERPARAMETERS["num_layers"]
BAND_EMBEDDING_DIMENSION = TRAINED_WEIGHTS["model.token_embedding.band_embedding.weight"].shape[1]
TYPE_EMBEDDING_DIMENSION = TRAINED_WEIGHTS["model.token_embedding.token_type_embedding.weight"].shape[1]

# ---- the example kilonova
TIER = "deep"
# Closer than the token diagram (z=0.2) so this fast-fading event keeps detections at the third visit.
REDSHIFT = 0.05
NUMBER_OF_VISITS = 3
FIRST_VISIT_DAYS_SINCE_MERGER = 1.0
BAND_LETTERS = ["R", "Z", "Y", "J", "H", "F"]
# the token that panel (b) encodes: a detection of the last visit, whose cell lies right below (b)
ENCODED_BAND_LETTER = "Y"
ENCODED_VISIT_INDEX = 2
# symbols of the token equation (eq:token) in the paper
FIELD_NAMES = [r"$\Delta t$", r"$b$", r"$q$", r"$m$", r"$\sigma$", r"$\mu^{(m)}$", r"$\mu^{(\sigma)}$"]
BAND_FIELD_INDEX = 1
MILLIMAGNITUDES_PER_MAGNITUDE = 1000
INDEX_TO_TOKEN_TYPE = {index: token_type for token_type, index in TOKEN_TYPE_TO_INDEX.items()}
INDEX_TO_BAND_LETTER = {index: letter for letter, index in BAND_TO_INDEX.items()}

# ---- panel (a): light curve
NUMBER_OF_MAGNITUDE_TICKS = 7
TIME_PADDING_DAYS = 1.5
TIME_TICK_SPACING_DAYS = 2

# ---- composition: one equal-aspect axes over the whole figure, data units are inches
FIGURE_WIDTH = 12.7
FIGURE_TOP = 10.7
FIGURE_BOTTOM = 0.95
FIGURE_HEIGHT = FIGURE_TOP - FIGURE_BOTTOM
INPUT_RECTANGLE = (0.6, 6.45, 3.7, 3.75)
TEXT_SIZE = 12.5
MATH_TEXT_SIZE = 17
PANEL_LABEL_SIZE = 16
INPUT_TICK_LABEL_SIZE = 13.5
INPUT_AXIS_LABEL_SIZE = 14.5
INPUT_BAND_LABEL_SCALE = 1.45
CONNECTOR_COLOR = "0.35"
CONNECTOR_WIDTH = 2.2

# ---- panel (b): embedding of one token
TOKEN_CENTER_X = 8.95
VISIT_COLORS = [("#ddd6f0", "#8d7fc4"), ("#d3e9f6", "#5f9ec4"), ("#f7f1c8", "#c9bd5a")]
# observation embedding: b and q are looked up in learned tables, then concatenated with the numbers
EMBEDDING_BOTTOM = 6.8
EMBEDDING_TOP = INPUT_RECTANGLE[1] + INPUT_RECTANGLE[3]  # level with panel (a)
EMBEDDING_WIDTH = 6.3
VECTOR_BOTTOM = 8.6
VECTOR_HEIGHT = 0.42
EMBEDDING_CELL_WIDTH = 0.3
NUMBER_CELL_WIDTH = 0.6
VECTOR_GROUP_GAP = 0.35
CONCATENATION_Y = 8.3
LINEAR_CENTER_Y = 7.45
LINEAR_WIDTH = 2.2
LINEAR_HEIGHT = 0.46
TYPE_EMBEDDING_FILL = "0.8"
SUM_CENTER_Y = 6.1
TIME2VEC_CENTER_X = 6.65
OPERATION_BOX_HEIGHT = 0.72

# ---- panel (c): input sequence
SEQUENCE_LEFT = 0.6
SEQUENCE_CELL_WIDTH = 0.56
SEQUENCE_BOTTOM = 4.75
SEQUENCE_HEIGHT = 0.36
GLOBAL_FILL = "0.85"
NUMBER_OF_GLOBAL_TOKENS = 2
ENCODED_TOKEN_INDEX = (
    NUMBER_OF_GLOBAL_TOKENS
    + ENCODED_VISIT_INDEX * len(BAND_LETTERS)
    + BAND_LETTERS.index(ENCODED_BAND_LETTER)
)
ENCODED_TOKEN_X = SEQUENCE_LEFT + (ENCODED_TOKEN_INDEX + 0.5) * SEQUENCE_CELL_WIDTH
VISIT_LABEL_Y = 4.2

# ---- panel (d): encoder, read right to left
TRUNK_Y = 2.75
ENCODER_LEFT = 5.3
ENCODER_RIGHT = 11.7
ENCODER_BOTTOM = 1.65
ENCODER_TOP = 3.6
RESIDUAL_Y = 1.88
SEQUENCE_TO_ENCODER_X = 12.25
LAYER_BOX_HEIGHT = 1.2
NORM_BOX_WIDTH = 0.72
SUBLAYER_BOX_WIDTH = 1.0
# x centers, right to left
FIRST_SPLIT_X = 11.35
ATTENTION_NORM_X = 10.85
ATTENTION_X = 9.75
ATTENTION_SUM_X = 8.85
SECOND_SPLIT_X = 8.55
FEEDFORWARD_NORM_X = 8.05
FEEDFORWARD_X = 7.05
FEEDFORWARD_SUM_X = 6.1
HEAD_CENTER_X = 4.6
HEAD_WIDTH = 1.24
HEAD_HEIGHT = 1.4
OUTPUT_CENTER_X = 2.55
OUTPUT_WIDTH = 1.9
OUTPUT_HEIGHT = 0.52
OUTPUT_CENTER_Y = {"KN": TRUNK_Y + 0.4, "non-KN": TRUNK_Y - 0.4}
SUM_RADIUS = 0.19


def load_example_kilonova():
    """Spectra, time grid and one noisy photometry realisation of the example kilonova."""
    paths = load_paths()
    lanl_spectra_path = str(paths.lanl_spectra)
    catalog = load_lanl_catalog_metadata(lanl_spectra_path)
    ejecta_catalog = load_ejecta_catalog(lanl_spectra_path)
    wavelength_rest_aa = load_lanl_wavelength_grid(lanl_spectra_path)

    simulation_id = select_simulation(ejecta_catalog, EJECTA_RUN_TYPE, EJECTA_WIND, EJECTA_PARAMETERS)
    simulation_rows = catalog[catalog["simulation_id"] == simulation_id]
    time_days = (
        simulation_rows.drop_duplicates("time_index").sort_values("time_index")["time_days"].to_numpy()
    )
    simulation_spectra = load_simulation_spectra(simulation_id, lanl_spectra_path)

    constants = build_tier_constants(TIER)
    photometry = photometry_for_angle(
        simulation_spectra,
        time_days,
        wavelength_rest_aa,
        ANGLE_INDEX,
        constants,
        REDSHIFT,
        np.random.default_rng(NOISE_SEED),
    )
    return {
        "simulation_spectra": simulation_spectra,
        "time_days": time_days,
        "wavelength_rest_aa": wavelength_rest_aa,
        "constants": constants,
        "photometry": photometry,
    }


def light_curve_panel_data(example):
    # all six Roman filters on the curves (the model's band vocabulary is tier-agnostic); the
    # observed points follow the deep cadence, so R062 draws a curve and no point
    bands = list(ALL_ROMAN_BANDS)
    curves = true_light_curves(
        example["simulation_spectra"], example["time_days"], example["wavelength_rest_aa"], bands, REDSHIFT
    )
    visits = observed_visits(example["photometry"], example["constants"])
    return curves, visits, bands


def raw_tokens_at_visit(example, visit_index):
    """Per-band raw token values of one visit, one row per band in FIELD_NAMES order."""
    constants = example["constants"]
    photometry = example["photometry"]

    # the six-band vocabulary of the model: a band the tier never observes (R062 in deep) is shown
    # as an 'n' token here, although the live deep windows simply carry no R062 row
    bands = list(ALL_ROMAN_BANDS)
    days_since_first_visit = visit_index * BASE_CADENCE_DAYS
    visit_day = FIRST_VISIT_DAYS_SINCE_MERGER + days_since_first_visit
    visit_bands = bands_observed_at_visit(visit_index, list(constants["bands"]), constants["anchor_band"])
    band_index, observed, detected, mag_observed, mag_err, mag_limit = [], [], [], [], [], []
    for band in bands:
        band_index.append(BAND_TO_INDEX[band[0]])
        observed.append(band in visit_bands)
        band_rows = photometry[photometry["band_letter"] == band[0]]
        if band_rows.empty:
            detected.append(False)
            mag_observed.append(np.nan)
            mag_err.append(np.nan)
            mag_limit.append(np.nan)
            continue
        days_from_visit = (band_rows["days_since_merger"] - visit_day).abs()
        nearest = band_rows.iloc[days_from_visit.argsort().iloc[0]]
        detected.append(
            bool(nearest["detected"] and np.isfinite(nearest["mag_observed"])) and band in visit_bands
        )
        mag_observed.append(nearest["mag_observed"])
        mag_err.append(nearest["mag_err"])
        mag_limit.append(nearest["mag_limit_5sigma"])
    tokens, _ = _vectorize_tokens(
        object_code=np.zeros(len(bands), dtype=np.int64),
        band_index=np.array(band_index),
        day=np.full(len(bands), float(days_since_first_visit)),
        observed=np.array(observed),
        detected=np.array(detected),
        snr=None,
        mag_observed=np.array(mag_observed, dtype=float),
        mag_err=np.array(mag_err, dtype=float),
        mag_limit_5sigma=np.array(mag_limit, dtype=float),
    )
    rows = []
    numeric_rows = []
    for position in range(len(bands)):
        has_magnitude = np.isfinite(tokens["mag"][position])
        has_sigma = np.isfinite(tokens["sigma_mag"][position])
        sigma_millimagnitudes = tokens["sigma_mag"][position] * MILLIMAGNITUDES_PER_MAGNITUDE
        rows.append(
            [
                f"{tokens['day'][position]:.0f}",
                INDEX_TO_BAND_LETTER[int(tokens["band_index"][position])],
                INDEX_TO_TOKEN_TYPE[int(tokens["token_type_index"][position])],
                f"{tokens['mag'][position]:.2f}" if has_magnitude else "",
                f"{sigma_millimagnitudes:.0f}" if has_sigma else "",
                "1" if has_magnitude else "0",
                "1" if has_sigma else "0",
            ]
        )
        numeric_rows.append(
            {
                "day": float(tokens["day"][position]),
                "magnitude": float(tokens["mag"][position]),
                "sigma": float(tokens["sigma_mag"][position]),
            }
        )
    return rows, numeric_rows


def standardized_token(values, numeric):
    """The token row as the embedding receives it: magnitude and sigma standardized with the
    train statistics, missing values set to zero. Delta t enters Time2Vec unscaled."""
    with open(NORMALIZATION_PATH) as handle:
        normalization = json.load(handle)
    standardized = list(values)
    magnitude_column = FIELD_NAMES.index(r"$m$")
    sigma_column = FIELD_NAMES.index(r"$\sigma$")
    if np.isfinite(numeric["magnitude"]):
        magnitude = (numeric["magnitude"] - normalization["MAG_MEAN"]) / normalization["MAG_STD"]
        standardized[magnitude_column] = f"{magnitude:.2f}".replace("-", "\u2212")
    else:
        standardized[magnitude_column] = "0"
    if np.isfinite(numeric["sigma"]):
        sigma = (numeric["sigma"] - normalization["SIGMA_MAG_MEAN"]) / normalization["SIGMA_MAG_STD"]
        standardized[sigma_column] = f"{sigma:.2f}".replace("-", "\u2212")
    else:
        standardized[sigma_column] = "0"
    return standardized


def true_light_curves(simulation_spectra, time_days, wavelength_rest_aa, bands, redshift):
    """{band: (days_since_merger, mag_true)} without noise, over the full LANL time grid."""
    days, magnitudes_per_band = [], {band: [] for band in bands}
    for time_index, rest_time in enumerate(time_days):
        flux_rest = simulation_spectra.get((ANGLE_INDEX, time_index))
        if flux_rest is None:
            continue
        magnitudes = magnitudes_for_bands(wavelength_rest_aa, flux_rest, redshift, bands)
        days.append(float(rest_time) * (1.0 + redshift))
        for band in bands:
            magnitudes_per_band[band].append(float(magnitudes[band]))
    days = np.array(days)
    return {band: (days, np.array(magnitudes_per_band[band])) for band in bands}


def observed_visits(photometry, constants):
    """[(visit_index, band, day, mag, mag_err)] for the detected bands among those the deep cadence
    observes at each visit."""
    rows = []
    for visit_index in range(NUMBER_OF_VISITS):
        day = FIRST_VISIT_DAYS_SINCE_MERGER + visit_index * BASE_CADENCE_DAYS
        for band in bands_observed_at_visit(visit_index, constants["bands"], constants["anchor_band"]):
            band_rows = photometry[photometry["band_letter"] == band[0]]
            nearest = band_rows.iloc[(band_rows["days_since_merger"] - day).abs().argsort().iloc[0]]
            if nearest["detected"] and np.isfinite(nearest["mag_observed"]):
                rows.append((visit_index, band, day, nearest["mag_observed"], nearest["mag_err"]))
    return rows


def draw_input_panel(axes, curves, visits, bands):
    time_min = FIRST_VISIT_DAYS_SINCE_MERGER - TIME_PADDING_DAYS
    time_max = FIRST_VISIT_DAYS_SINCE_MERGER + (NUMBER_OF_VISITS - 1) * BASE_CADENCE_DAYS + TIME_PADDING_DAYS
    magnitudes = np.array([magnitude for _, _, _, magnitude, _ in visits])
    faintest_magnitude = magnitudes.max() + 1.0
    brightest_magnitude = magnitudes.min() - 0.8

    for band in bands:
        days, magnitude = curves[band]
        in_range = (days >= time_min) & (days <= time_max)
        axes.plot(days[in_range], magnitude[in_range], color=BAND_COLORS[band], linewidth=1.6, zorder=1)
        # label where the curve leaves the panel: at the right edge, or where it drops below the y range
        visible_indices = np.where(in_range & (magnitude <= faintest_magnitude))[0]
        last_visible = visible_indices[-1]
        at_right_edge = last_visible == np.where(in_range)[0][-1]
        axes.text(
            time_max + 0.15 if at_right_edge else days[last_visible] + 0.15,
            magnitude[last_visible],
            band,
            color=BAND_COLORS[band],
            fontsize=9,
            ha="left",
            va="center" if at_right_edge else "bottom",
            zorder=2,
            clip_on=False,
            path_effects=[patheffects.withStroke(linewidth=0.6, foreground="k")],
        )

    for _, band, day, magnitude, magnitude_error in visits:
        axes.errorbar(
            day,
            magnitude,
            yerr=magnitude_error,
            fmt="o",
            ms=8,
            color=BAND_COLORS[band],
            ecolor=BAND_COLORS[band],
            elinewidth=1.4,
            mec="k",
            mew=0.8,
            zorder=3,
        )

    axes.set_xlim(time_min, time_max)
    axes.set_xticks(np.arange(0, time_max, TIME_TICK_SPACING_DAYS))
    axes.set_ylim(faintest_magnitude, brightest_magnitude)
    first_tick = np.ceil(brightest_magnitude)
    axes.set_yticks(np.arange(first_tick, first_tick + NUMBER_OF_MAGNITUDE_TICKS))
    axes.set_xlabel("days since merger")
    axes.set_ylabel("AB magnitude")


def band_color(letter):
    return BAND_COLORS[[band for band in BAND_COLORS if band[0] == letter][0]]


def band_stroke(linewidth):
    return [patheffects.withStroke(linewidth=linewidth, foreground="k")]


def draw_rounded_box(
    axes,
    center,
    width,
    height,
    face_color,
    edge_color,
    text=None,
    math_text=None,
    rotation=0,
    font_size=TEXT_SIZE,
    rounding=0.08,
    linewidth=1.4,
    zorder=3,
):
    x_center, y_center = center
    axes.add_patch(
        FancyBboxPatch(
            (x_center - width / 2, y_center - height / 2),
            width,
            height,
            boxstyle=f"round,pad=0,rounding_size={rounding}",
            facecolor=face_color,
            edgecolor=edge_color,
            linewidth=linewidth,
            zorder=zorder,
        )
    )
    if math_text is not None:
        axes.text(
            x_center,
            y_center - 0.13,
            math_text,
            ha="center",
            va="center",
            fontsize=MATH_TEXT_SIZE,
            zorder=zorder + 1,
        )
        y_center += 0.15
    if text is not None:
        axes.text(
            x_center,
            y_center,
            text,
            ha="center",
            va="center",
            rotation=rotation,
            fontsize=font_size,
            linespacing=1.35,
            zorder=zorder + 1,
        )


def draw_connector(axes, points):
    """A thick grey polyline between panels that ends in an arrow head."""
    if len(points) > 2:
        axes.plot(
            [x for x, _ in points[:-1]],
            [y for _, y in points[:-1]],
            color=CONNECTOR_COLOR,
            linewidth=CONNECTOR_WIDTH,
            solid_capstyle="projecting",
            zorder=2,
        )
    axes.add_patch(
        FancyArrowPatch(
            points[-2],
            points[-1],
            arrowstyle="-|>",
            mutation_scale=18,
            shrinkA=0,
            shrinkB=0,
            color=CONNECTOR_COLOR,
            linewidth=CONNECTOR_WIDTH,
            zorder=2,
        )
    )


def draw_observation_embedding(axes, x_center, token_values):
    """TokenEmbedding of training/model.py for one token: band and type embeddings, concatenated
    with the four numbers, then one linear layer and a layer norm."""
    draw_rounded_box(
        axes,
        (x_center, (EMBEDDING_BOTTOM + EMBEDDING_TOP) / 2),
        EMBEDDING_WIDTH,
        EMBEDDING_TOP - EMBEDDING_BOTTOM,
        "0.95",
        "black",
        rounding=0.15,
        zorder=1,
    )
    band_letter = token_values[0]
    numbers = token_values[2:]
    groups = [
        {
            "title": "filter\nembedding",
            "symbol": f"$\\mathbf{{e}}_b \\in \\mathbb{{R}}^{{{BAND_EMBEDDING_DIMENSION}}}$",
            "cells": [""] * BAND_EMBEDDING_DIMENSION,
            "cell_width": EMBEDDING_CELL_WIDTH,
            "color": band_color(band_letter),
        },
        {
            "title": "observation type\nembedding",
            "symbol": f"$\\mathbf{{e}}_q \\in \\mathbb{{R}}^{{{TYPE_EMBEDDING_DIMENSION}}}$",
            "cells": [""] * TYPE_EMBEDDING_DIMENSION,
            "cell_width": EMBEDDING_CELL_WIDTH,
            "color": TYPE_EMBEDDING_FILL,
        },
        {
            "title": "mag, error,\nmasks",
            "symbol": r"$m,\ \sigma,\ \mu^{(m)},\ \mu^{(\sigma)}$",
            "cells": numbers,
            "cell_width": NUMBER_CELL_WIDTH,
            "color": "white",
        },
    ]
    total_width = VECTOR_GROUP_GAP * (len(groups) - 1)
    for group in groups:
        total_width += len(group["cells"]) * group["cell_width"]

    x_left = x_center - total_width / 2
    group_centers = []
    for group in groups:
        group_width = len(group["cells"]) * group["cell_width"]
        x_group_center = x_left + group_width / 2
        group_centers.append(x_group_center)
        for cell_index, value in enumerate(group["cells"]):
            x_cell = x_left + cell_index * group["cell_width"]
            axes.add_patch(
                Rectangle(
                    (x_cell, VECTOR_BOTTOM),
                    group["cell_width"],
                    VECTOR_HEIGHT,
                    facecolor=group["color"],
                    edgecolor="black",
                    linewidth=0.9,
                    zorder=3,
                )
            )
            axes.text(
                x_cell + group["cell_width"] / 2,
                VECTOR_BOTTOM + VECTOR_HEIGHT / 2,
                value,
                ha="center",
                va="center",
                fontsize=TEXT_SIZE + 0.5,
                zorder=4,
            )
        axes.text(
            x_group_center,
            EMBEDDING_TOP - 0.38,
            group["title"],
            ha="center",
            va="center",
            fontsize=TEXT_SIZE + 0.5,
            zorder=3,
        )
        axes.text(
            x_group_center,
            EMBEDDING_TOP - 0.92,
            group["symbol"],
            ha="center",
            va="center",
            fontsize=MATH_TEXT_SIZE,
            zorder=3,
        )
        axes.plot(
            [x_group_center, x_group_center],
            [VECTOR_BOTTOM, CONCATENATION_Y],
            color=LINE_COLOR,
            linewidth=1.5,
            zorder=2,
        )
        x_left += group_width + VECTOR_GROUP_GAP

    axes.plot(
        [group_centers[0], group_centers[-1]],
        [CONCATENATION_Y, CONCATENATION_Y],
        color=LINE_COLOR,
        linewidth=1.5,
        zorder=2,
    )
    draw_polyline_arrow(
        axes, [(ENCODED_TOKEN_X, CONCATENATION_Y), (ENCODED_TOKEN_X, LINEAR_CENTER_Y + LINEAR_HEIGHT / 2)]
    )
    draw_rounded_box(
        axes,
        (ENCODED_TOKEN_X, LINEAR_CENTER_Y),
        LINEAR_WIDTH,
        LINEAR_HEIGHT,
        "white",
        "black",
        text="Linear + LayerNorm",
    )
    axes.plot(
        [ENCODED_TOKEN_X, ENCODED_TOKEN_X],
        [LINEAR_CENTER_Y - LINEAR_HEIGHT / 2, EMBEDDING_BOTTOM],
        color=LINE_COLOR,
        linewidth=1.5,
        zorder=2,
    )
    x_name_center = (x_center - EMBEDDING_WIDTH / 2 + ENCODED_TOKEN_X - LINEAR_WIDTH / 2) / 2
    axes.text(
        x_name_center,
        LINEAR_CENTER_Y + 0.15,
        "Observation Embedding",
        ha="center",
        va="center",
        fontsize=TEXT_SIZE,
        zorder=3,
    )
    axes.text(
        x_name_center,
        LINEAR_CENTER_Y - 0.17,
        r"$\phi_{\rm obs}(\mathbf{x}_{i,v,b})$",
        ha="center",
        va="center",
        fontsize=MATH_TEXT_SIZE,
        zorder=3,
    )


def draw_token_panel(axes, token_values):
    """The observation embedding of one token plus its Time2Vec encoding."""
    draw_observation_embedding(axes, TOKEN_CENTER_X, token_values)
    draw_sum_symbol(axes, ENCODED_TOKEN_X, SUM_CENTER_Y, radius=SUM_RADIUS)
    draw_polyline_arrow(
        axes,
        [(ENCODED_TOKEN_X, EMBEDDING_BOTTOM), (ENCODED_TOKEN_X, SUM_CENTER_Y + SUM_RADIUS)],
    )
    time2vec_width = 1.7
    draw_rounded_box(
        axes,
        (TIME2VEC_CENTER_X, SUM_CENTER_Y),
        time2vec_width,
        OPERATION_BOX_HEIGHT,
        "0.93",
        "black",
        text="Time2Vec",
        math_text=r"$T(\Delta t)$",
    )
    draw_polyline_arrow(
        axes,
        [
            (TIME2VEC_CENTER_X + time2vec_width / 2, SUM_CENTER_Y),
            (ENCODED_TOKEN_X - SUM_RADIUS, SUM_CENTER_Y),
        ],
    )
    return {
        "left": (TOKEN_CENTER_X - EMBEDDING_WIDTH / 2, (EMBEDDING_BOTTOM + EMBEDDING_TOP) / 2),
        "sum_bottom": (ENCODED_TOKEN_X, SUM_CENTER_Y - SUM_RADIUS),
    }


def draw_input_sequence(axes):
    """[CLS], z and the tokens of the three visits, one colour per visit."""
    names = ["[CLS]", "$z$"] + [letter for _ in range(NUMBER_OF_VISITS) for letter in BAND_LETTERS]
    y_top = SEQUENCE_BOTTOM + SEQUENCE_HEIGHT
    for index, name in enumerate(names):
        x = SEQUENCE_LEFT + index * SEQUENCE_CELL_WIDTH
        is_band = index >= 2
        if is_band:
            # the label names a token of that band, not the band itself
            label = f"$h_{{\\mathrm{{{name}}}}}$"
            visit_index = (index - 2) // len(BAND_LETTERS)
            face_color = VISIT_COLORS[visit_index][0]
        else:
            label = name
            face_color = GLOBAL_FILL
        axes.add_patch(
            Rectangle(
                (x, SEQUENCE_BOTTOM),
                SEQUENCE_CELL_WIDTH,
                SEQUENCE_HEIGHT,
                facecolor=face_color,
                edgecolor="black",
                linewidth=0.6,
                zorder=3,
            )
        )
        axes.text(
            x + SEQUENCE_CELL_WIDTH / 2,
            SEQUENCE_BOTTOM - 0.08,
            label,
            ha="center",
            va="top",
            fontsize={"[CLS]": TEXT_SIZE, "$z$": MATH_TEXT_SIZE + 1}.get(name, MATH_TEXT_SIZE),
            rotation=90 if name == "[CLS]" else 0,
            color=band_color(name) if is_band else "black",
            path_effects=band_stroke(0.5) if is_band else None,
        )
    sequence_right = SEQUENCE_LEFT + len(names) * SEQUENCE_CELL_WIDTH
    axes.add_patch(
        Rectangle(
            (SEQUENCE_LEFT, SEQUENCE_BOTTOM),
            sequence_right - SEQUENCE_LEFT,
            SEQUENCE_HEIGHT,
            fill=False,
            edgecolor="black",
            linewidth=1.4,
            zorder=4,
        )
    )
    for visit_index in range(NUMBER_OF_VISITS):
        x_visit_left = SEQUENCE_LEFT + (2 + visit_index * len(BAND_LETTERS)) * SEQUENCE_CELL_WIDTH
        axes.plot(
            [x_visit_left, x_visit_left], [SEQUENCE_BOTTOM, y_top], color="black", linewidth=1.4, zorder=4
        )
        axes.text(
            x_visit_left + len(BAND_LETTERS) * SEQUENCE_CELL_WIDTH / 2,
            VISIT_LABEL_Y,
            f"visit {visit_index + 1}",
            ha="center",
            va="center",
            fontsize=TEXT_SIZE + 1.5,
            fontweight="bold",
            color=VISIT_COLORS[visit_index][1],
        )
    axes.text(
        sequence_right,
        y_top + 0.12,
        f"$H^{{(0)}} \\in \\mathbb{{R}}^{{{len(names)} \\times {D_MODEL}}}$",
        ha="right",
        va="bottom",
        fontsize=MATH_TEXT_SIZE,
    )
    return {
        "top": y_top,
        "right": (sequence_right, SEQUENCE_BOTTOM + SEQUENCE_HEIGHT / 2),
    }


def draw_trunk_arrow(axes, x_from, x_to):
    draw_polyline_arrow(axes, [(x_from, TRUNK_Y), (x_to, TRUNK_Y)])


def draw_residual_below(axes, x_split, x_sum):
    draw_polyline_arrow(
        axes,
        [(x_split, TRUNK_Y), (x_split, RESIDUAL_Y), (x_sum, RESIDUAL_Y), (x_sum, TRUNK_Y - SUM_RADIUS)],
    )


def draw_encoder_panel(axes):
    """Pre-norm encoder block read right to left, then the classification head and its outputs."""
    draw_rounded_box(
        axes,
        ((ENCODER_LEFT + ENCODER_RIGHT) / 2, (ENCODER_BOTTOM + ENCODER_TOP) / 2),
        ENCODER_RIGHT - ENCODER_LEFT,
        ENCODER_TOP - ENCODER_BOTTOM,
        PANEL_FILL,
        PANEL_EDGE,
        rounding=0.22,
        linewidth=1.6,
        zorder=1,
    )
    axes.text(
        (ENCODER_LEFT + ENCODER_RIGHT) / 2,
        ENCODER_BOTTOM - 0.15,
        f"${NUM_LAYERS}\\times$",
        ha="center",
        va="top",
        fontsize=MATH_TEXT_SIZE + 3,
    )

    # ---- attention sub-layer
    axes.plot([ENCODER_RIGHT, FIRST_SPLIT_X], [TRUNK_Y, TRUNK_Y], color=LINE_COLOR, linewidth=1.5, zorder=2)
    draw_trunk_arrow(axes, FIRST_SPLIT_X, ATTENTION_NORM_X + NORM_BOX_WIDTH / 2)
    draw_rounded_box(
        axes,
        (ATTENTION_NORM_X, TRUNK_Y),
        NORM_BOX_WIDTH,
        LAYER_BOX_HEIGHT,
        YELLOW_FILL,
        YELLOW_EDGE,
        text="Layer\nNorm",
    )
    draw_rounded_box(
        axes,
        (ATTENTION_X, TRUNK_Y),
        SUBLAYER_BOX_WIDTH,
        LAYER_BOX_HEIGHT,
        ORANGE_FILL,
        ORANGE_EDGE,
        text=f"MHA\n{NUM_HEADS} heads",
    )
    x_norm_left = ATTENTION_NORM_X - NORM_BOX_WIDTH / 2
    x_attention_right = ATTENTION_X + SUBLAYER_BOX_WIDTH / 2
    x_fork = (x_norm_left + x_attention_right) / 2
    for y_offset in (-0.38, 0.0, 0.38):
        draw_polyline_arrow(
            axes,
            [
                (x_norm_left, TRUNK_Y),
                (x_fork, TRUNK_Y),
                (x_fork, TRUNK_Y + y_offset),
                (x_attention_right, TRUNK_Y + y_offset),
            ],
        )
    draw_trunk_arrow(axes, ATTENTION_X - SUBLAYER_BOX_WIDTH / 2, ATTENTION_SUM_X + SUM_RADIUS)
    draw_sum_symbol(axes, ATTENTION_SUM_X, TRUNK_Y, radius=SUM_RADIUS)
    draw_residual_below(axes, FIRST_SPLIT_X, ATTENTION_SUM_X)

    # ---- feed-forward sub-layer
    axes.plot(
        [ATTENTION_SUM_X - SUM_RADIUS, SECOND_SPLIT_X],
        [TRUNK_Y, TRUNK_Y],
        color=LINE_COLOR,
        linewidth=1.5,
        zorder=2,
    )
    draw_trunk_arrow(axes, SECOND_SPLIT_X, FEEDFORWARD_NORM_X + NORM_BOX_WIDTH / 2)
    draw_rounded_box(
        axes,
        (FEEDFORWARD_NORM_X, TRUNK_Y),
        NORM_BOX_WIDTH,
        LAYER_BOX_HEIGHT,
        YELLOW_FILL,
        YELLOW_EDGE,
        text="Layer\nNorm",
    )
    draw_trunk_arrow(axes, FEEDFORWARD_NORM_X - NORM_BOX_WIDTH / 2, FEEDFORWARD_X + SUBLAYER_BOX_WIDTH / 2)
    draw_rounded_box(
        axes,
        (FEEDFORWARD_X, TRUNK_Y),
        SUBLAYER_BOX_WIDTH,
        LAYER_BOX_HEIGHT,
        BLUE_FILL,
        BLUE_EDGE,
        text=f"Feed\nForward\n$d_{{ff}} = {D_FEEDFORWARD}$",
    )
    draw_trunk_arrow(axes, FEEDFORWARD_X - SUBLAYER_BOX_WIDTH / 2, FEEDFORWARD_SUM_X + SUM_RADIUS)
    draw_sum_symbol(axes, FEEDFORWARD_SUM_X, TRUNK_Y, radius=SUM_RADIUS)
    draw_residual_below(axes, SECOND_SPLIT_X, FEEDFORWARD_SUM_X)

    # ---- classification head on the [CLS] output, and the two classes
    draw_trunk_arrow(axes, FEEDFORWARD_SUM_X - SUM_RADIUS, HEAD_CENTER_X + HEAD_WIDTH / 2)
    draw_rounded_box(
        axes,
        (HEAD_CENTER_X, TRUNK_Y),
        HEAD_WIDTH,
        HEAD_HEIGHT,
        GREEN_FILL,
        GREEN_EDGE,
        text="Classification\nhead",
    )
    for label, y_center in OUTPUT_CENTER_Y.items():
        draw_rounded_box(
            axes,
            (OUTPUT_CENTER_X, y_center),
            OUTPUT_WIDTH,
            OUTPUT_HEIGHT,
            "white",
            "0.35",
            text=label,
        )
        draw_polyline_arrow(
            axes, [(HEAD_CENTER_X - HEAD_WIDTH / 2, y_center), (OUTPUT_CENTER_X + OUTPUT_WIDTH / 2, y_center)]
        )
    return {"top_left": (ENCODER_LEFT, ENCODER_TOP)}


def add_panel_label(axes, x, y, label):
    axes.text(x, y, label, ha="left", va="bottom", fontsize=PANEL_LABEL_SIZE, fontweight="bold")


def main():
    example = load_example_kilonova()
    curves, visits, bands = light_curve_panel_data(example)
    visit_values, visit_numeric = raw_tokens_at_visit(example, ENCODED_VISIT_INDEX)
    position = BAND_LETTERS.index(ENCODED_BAND_LETTER)
    # Delta t is not part of the embedding input: it enters Time2Vec
    token_values = standardized_token(visit_values[position], visit_numeric[position])[1:]

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["mathtext.fontset"] = "cm"
    figure = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))
    axes = figure.add_axes([0, 0, 1, 1])
    axes.set_xlim(0, FIGURE_WIDTH)
    axes.set_ylim(FIGURE_BOTTOM, FIGURE_TOP)
    axes.set_aspect("equal")
    axes.axis("off")

    left, bottom, width, height = INPUT_RECTANGLE
    axes_input = figure.add_axes(
        [
            left / FIGURE_WIDTH,
            (bottom - FIGURE_BOTTOM) / FIGURE_HEIGHT,
            width / FIGURE_WIDTH,
            height / FIGURE_HEIGHT,
        ]
    )
    draw_input_panel(axes_input, curves, visits, bands)
    axes_input.tick_params(labelsize=INPUT_TICK_LABEL_SIZE)
    axes_input.xaxis.label.set_size(INPUT_AXIS_LABEL_SIZE)
    axes_input.yaxis.label.set_size(INPUT_AXIS_LABEL_SIZE)
    for text in axes_input.texts:
        text.set_fontsize(text.get_fontsize() * INPUT_BAND_LABEL_SCALE)

    tokens_anchors = draw_token_panel(axes, token_values)
    sequence_anchors = draw_input_sequence(axes)
    encoder_anchors = draw_encoder_panel(axes)

    # (a) -> (b)
    input_right = left + width + 0.9
    tokens_left_x, tokens_middle_y = tokens_anchors["left"]
    draw_connector(axes, [(input_right, tokens_middle_y), (tokens_left_x - 0.08, tokens_middle_y)])

    # (b) -> (c)
    sum_x, sum_y = tokens_anchors["sum_bottom"]
    draw_connector(axes, [(sum_x, sum_y), (sum_x, sequence_anchors["top"] + 0.03)])

    # (c) -> (d): the sequence enters the encoder from the right
    sequence_right_x, sequence_middle_y = sequence_anchors["right"]
    draw_connector(
        axes,
        [
            (sequence_right_x + 0.05, sequence_middle_y),
            (SEQUENCE_TO_ENCODER_X, sequence_middle_y),
            (SEQUENCE_TO_ENCODER_X, TRUNK_Y),
            (ENCODER_RIGHT, TRUNK_Y),
        ],
    )

    add_panel_label(axes, left, bottom + height + 0.05, "(a)")
    add_panel_label(axes, tokens_anchors["left"][0], bottom + height + 0.05, "(b)")
    add_panel_label(axes, SEQUENCE_LEFT, sequence_anchors["top"] + 0.12, "(c)")
    add_panel_label(axes, encoder_anchors["top_left"][0], encoder_anchors["top_left"][1] + 0.05, "(d)")

    figure.savefig(OUTPUT_PATH, bbox_inches="tight")
    print("saved", OUTPUT_PATH)


if __name__ == "__main__":
    main()
