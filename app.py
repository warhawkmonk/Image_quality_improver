"""Streamlit UI for selecting and running trained Image Quality Improver models."""

from __future__ import annotations

import os
from typing import Any

# Force Streamlit to run strictly on CPU (never touch GPU/CUDA).
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from PIL import Image
import streamlit as st

from model_utils import (
    ModelSpec,
    get_available_models,
    get_device,
    get_device_label,
    load_8ep_results,
    load_model,
    load_sample_images,
    pil_to_png_bytes,
    prepare_custom_refs,
    run_enhancement,
    sample_dataset_refs,
)

st.set_page_config(
    page_title="Image Quality Improver",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model weights...")
def cached_load_model(model_id: str) -> tuple[Any, ModelSpec, dict[str, Any]]:
    specs = {m.id: m for m in get_available_models()}
    spec = specs[model_id]
    model, meta = load_model(spec, get_device())
    return model, spec, meta


@st.cache_data(show_spinner=False)
def cached_sample_images() -> dict[str, Image.Image]:
    return load_sample_images(limit=8)


@st.cache_data(show_spinner="Sampling reference images...")
def cached_dataset_refs(k: int, seed: int) -> tuple[Any, list[Image.Image]]:
    return sample_dataset_refs(k=k, seed=seed, ref_size=128)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _render_refsr_debug(dbg: dict[str, Any] | None, ref_pils: list[Image.Image]) -> None:
    if not dbg or not ref_pils:
        return
    with st.expander("External reference selection & gate diagnostics", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Avg Gate", f"{dbg['avg_gate']:.2f}")
        c2.metric("Selection Entropy", f"{dbg['entropy']:.2f} / {dbg['max_entropy']:.2f}")
        c3.metric("Active Patches", f"{dbg['avg_used_patches']:.1f} / 192")
        c4.metric("Tiles Processed", f"{dbg.get('tiles', 1)}")

        probs = dbg["img_probs"][0].numpy()
        order = probs.argsort()[::-1]
        st.caption("Candidate reference images ordered by learned selection weight (averaged across tiles):")
        cols = st.columns(min(6, len(order)))
        for slot, idx in enumerate(order):
            with cols[slot % len(cols)]:
                st.image(
                    ref_pils[int(idx)],
                    caption=f"Ref #{int(idx) + 1} · {probs[int(idx)]:.1%}",
                    width="stretch",
                )


def _render_benchmarks_tab() -> None:
    st.subheader("8-Epoch Head-to-Head Benchmark")
    st.caption(
        "Evaluated on the exact same held-out split (`16,753` train / `400` unseen val crops, `seed=42`) "
        "plus the unseen test image `image_dict_0.json` (`128×128` RGB)."
    )
    data = load_8ep_results()
    if not data:
        st.info("No saved benchmark file found at `model/compare_8ep/results.json`.")
        return

    t = data.get("train_time_s", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("DenoiseCNN (8 ep)", f"{t.get('denoiser_cnn_8ep', 0):.1f} s", "186K params")
    c2.metric("SuperResCNN (Clean, 8 ep)", f"{t.get('sr_clean_8ep', 0):.1f} s", "299K params")
    c3.metric("SuperResCNN (Noisy, 8 ep)", f"{t.get('sr_noisy_8ep', 0):.1f} s", "299K params")
    c4.metric("RefSRNet (Noisy, 8 ep)", f"{t.get('refsr_noisy_8ep', 0):.1f} s", "566K params")

    if "denoise_impulse" in data.get("val_400", {}):
        dn = data["val_400"]["denoise_impulse"]
        dn_base = dn["baseline"]["psnr"]
        dn_out = dn["denoiser_cnn_8ep"]["psnr"]
        st.markdown(
            f"**Grayscale Impulse Denoiser (`DenoiseCNN`, 8 ep):** `{dn_base:.2f} dB → {dn_out:.2f} dB` "
            f"(`{dn_out - dn_base:+.2f} dB`, MAE `{dn['baseline']['mae']:.2f} → 1.69`) | "
            "**Heavy Blur Restorer (`DeblurUNet`, 8 ep):** `20.62 → 23.88 dB (+3.26 dB)` at σ=2.5, "
            "`19.11 → 22.21 dB (+3.11 dB)` at σ=4.0 (`614.0 s`)."
        )

    val_rows = []
    for cond_key, cond_label in [("clean_2x", "Clean 2× (400 val)"), ("noisy_2x", "Noisy 2× (400 val)")]:
        block = data["val_400"][cond_key]
        b_psnr = block["bicubic"]["psnr"]
        for m_key, m_label in [
            ("bicubic", "Bicubic baseline"),
            ("sr_clean_8ep", "SuperResCNN (clean 8 ep)"),
            ("sr_noisy_8ep", "SuperResCNN (noisy 8 ep)"),
            ("refsr_noisy_8ep", "RefSRNet (noisy 8 ep)"),
        ]:
            row = block[m_key]
            val_rows.append(
                {
                    "Condition": cond_label,
                    "Model": m_label,
                    "PSNR (dB)": round(row["psnr"], 2),
                    "Gain vs Bicubic": f"{row['psnr'] - b_psnr:+.2f} dB",
                    "MAE": round(row["mae"], 2),
                }
            )
    st.markdown("#### Unseen Validation Set (`400` crops)")
    st.dataframe(val_rows, width="stretch", hide_index=True)

    test_rows = []
    for cond_key, cond_label in [("clean_2x", "Clean 2× (image_dict_0)"), ("noisy_2x", "Noisy 2× (image_dict_0)")]:
        block = data["test_image_0"][cond_key]
        b_psnr = block["bicubic"]["psnr"]
        for m_key, m_label in [
            ("bicubic", "Bicubic baseline"),
            ("sr_clean_8ep", "SuperResCNN (clean 8 ep)"),
            ("sr_noisy_8ep", "SuperResCNN (noisy 8 ep)"),
            ("refsr_noisy_8ep", "RefSRNet (noisy 8 ep)"),
        ]:
            row = block[m_key]
            test_rows.append(
                {
                    "Condition": cond_label,
                    "Model": m_label,
                    "PSNR (dB)": round(row["psnr"], 2),
                    "Gain vs Bicubic": f"{row['psnr'] - b_psnr:+.2f} dB",
                    "MAE": round(row["mae"], 2),
                }
            )
    st.markdown("#### Unseen Test Image (`image_dict_0.json`, `128×128`)")
    st.dataframe(test_rows, width="stretch", hide_index=True)

    st.info(
        "**Quick recommendation:** Use **DeblurUNet — 8 ep** for heavily blurred photos, "
        "**SuperResCNN — 8 ep (Clean 2×)** for clean small images, "
        "**RefSRNet — 8 ep (Noisy 2×)** for noisy/degraded images, "
        "and **DenoiseCNN — 8 ep** for heavy grayscale impulse noise."
    )


# ---------------------------------------------------------------------------
# App Header
# ---------------------------------------------------------------------------
available_models = get_available_models()
if not available_models:
    st.error("No trained model checkpoints found under `model/`. Train a model first.")
    st.stop()

spec_by_id = {s.id: s for s in available_models}

st.title("Image Quality Improver")
st.caption(
    "Select a trained super-resolution or denoising model, run tiled inference on any image size, "
    "or compare multiple models side-by-side."
)

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Controls")
    st.caption(f"Compute device: **{get_device_label()}**")

    mode = st.radio(
        "Mode",
        ["Enhance Image", "Compare Models"],
        horizontal=True,
    )

    if mode == "Enhance Image":
        selected_id = st.selectbox(
            "Model",
            options=[s.id for s in available_models],
            format_func=lambda mid: spec_by_id[mid].label,
            index=0,
        )
        selected_specs = [spec_by_id[selected_id]]
        with st.container(border=True):
            sel = selected_specs[0]
            st.markdown(f"**Best for:** {sel.best_for}")
            st.caption(f"{sel.summary}")
            st.caption(f"Scale: `{sel.scale}×` · Mode: `{sel.color_mode}` · Path: `{sel.rel_path}`")
    else:
        default_cmp = [
            mid for mid in ["ref_genfill_8ep", "deblur_unet", "sr_clean_8ep", "sr_noisy_8ep", "refsr_noisy_8ep"] if mid in spec_by_id
        ] or [available_models[0].id]
        selected_ids = st.multiselect(
            "Models to compare",
            options=[s.id for s in available_models],
            default=default_cmp,
            format_func=lambda mid: spec_by_id[mid].label,
        )
        selected_specs = [spec_by_id[mid] for mid in selected_ids]

    st.divider()
    st.markdown("**Input Options**")
    simulate = st.toggle(
        "Test mode (simulate degradation & measure PSNR)",
        value=False,
        help=(
            "When enabled, blurs/downscales and optionally adds noise to your uploaded image, "
            "then reconstructs it so you can measure PSNR and MAE against the original."
        ),
    )

    blur_sigma = 0.0
    gauss_std = 0.0
    sparse_ratio = 0.0
    sparse_scale = 40.0 / 255.0
    sim_seed = 42
    if simulate:
        preset = st.selectbox(
            "Degradation preset",
            ["Heavy blur (Deblur match)", "Noisy 2× (RefSR match)", "Clean 2× (SR match)", "Heavy sparse noise", "Custom"],
        )
        if preset == "Heavy blur (Deblur match)":
            blur_sigma, gauss_std, sparse_ratio, sparse_scale = 4.0, 0.0, 0.0, 0.0
        elif preset == "Noisy 2× (RefSR match)":
            blur_sigma, gauss_std, sparse_ratio, sparse_scale = 0.0, 0.04, 0.02, 40.0 / 255.0
        elif preset == "Clean 2× (SR match)":
            blur_sigma, gauss_std, sparse_ratio, sparse_scale = 0.0, 0.0, 0.0, 0.0
        elif preset == "Heavy sparse noise":
            blur_sigma, gauss_std, sparse_ratio, sparse_scale = 0.0, 0.0, 0.10, 50.0 / 255.0
        else:
            blur_sigma = st.slider("Gaussian blur sigma", 0.0, 8.0, 4.0, 0.25)
            gauss_std = st.slider("Gaussian noise std", 0.0, 0.12, 0.0, 0.005)
            sparse_ratio = st.slider("Sparse impulse ratio", 0.0, 0.20, 0.0, 0.01)
            sparse_scale = st.slider("Sparse noise strength (0-255)", 0, 120, 40, 5) / 255.0
        sim_seed = st.number_input("Noise seed", min_value=0, max_value=9999, value=42, step=1)

    with st.expander("Sliding-window tiling (large images)", expanded=False):
        use_tiling = st.toggle("Enable overlapping tiles", value=True)
        tile_size = st.select_slider("Tile size (px)", options=[96, 128, 192, 256, 384, 512], value=128)
        overlap = st.slider("Tile overlap (px)", min_value=0, max_value=64, value=16, step=8)

    needs_refsr = any(s.arch in ("refsr", "ref_genfill") for s in selected_specs)
    needs_genfill = any(s.arch == "ref_genfill" for s in selected_specs)
    ref_source = "Dataset pool"
    ref_k = 6
    ref_seed = 42
    ref_tau = 0.3
    fill_strength = 1.0
    genfill_center_hole = False
    uploaded_refs: list[Any] = []
    if needs_refsr:
        with st.expander("External reference settings (RefSR / RefGenFill)", expanded=True):
            ref_source = st.radio(
                "Reference source",
                ["Dataset pool", "Upload custom references"],
                horizontal=False,
            )
            if ref_source == "Dataset pool":
                ref_k = st.slider("Candidate references (K)", min_value=3, max_value=12, value=6, step=1)
                ref_seed = st.number_input("Reference pool seed", min_value=0, max_value=9999, value=42, step=1)
            else:
                uploaded_refs = st.file_uploader(
                    "Upload 1–12 reference images",
                    type=["png", "jpg", "jpeg", "webp"],
                    accept_multiple_files=True,
                )
            ref_tau = st.slider(
                "Selection temperature (tau)",
                min_value=0.1,
                max_value=1.5,
                value=0.3,
                step=0.05,
                help="Lower tau focuses more sharply on the top matching reference patches.",
            )
            if needs_genfill:
                fill_strength = st.slider(
                    "Generative fill strength",
                    min_value=0.0,
                    max_value=1.5,
                    value=1.0,
                    step=0.05,
                    help="Controls how strongly external reference textures are injected into blurry/missing areas.",
                )
                genfill_center_hole = st.toggle(
                    "Simulate center hole (generative fill test)",
                    value=False,
                    help="Blurs out the center 30% of the input so you can see RefGenFillNet fill it using external references.",
                )

# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab_run, tab_bench = st.tabs(["Workspace", "Saved Benchmarks"])

with tab_bench:
    _render_benchmarks_tab()

with tab_run:
    input_choice_col, info_col = st.columns([1.2, 1.8])
    with input_choice_col:
        img_source = st.radio(
            "Image source",
            ["Upload image", "Built-in sample image"],
            horizontal=True,
        )

    input_img: Image.Image | None = None
    input_name = "enhanced"
    if img_source == "Upload image":
        uploaded = st.file_uploader(
            "Choose an image to improve (PNG, JPG, WebP)",
            type=["png", "jpg", "jpeg", "webp"],
        )
        if uploaded is not None:
            input_img = Image.open(uploaded).convert("RGB")
            input_name = uploaded.name.rsplit(".", 1)[0]
    else:
        samples = cached_sample_images()
        if samples:
            sample_key = st.selectbox("Sample image", options=list(samples.keys()), index=0)
            input_img = samples[sample_key]
            input_name = sample_key.replace("[", "_").replace("]", "")
        else:
            st.warning("Could not load sample images.")

    if input_img is None:
        st.info("Upload an image or switch to **Built-in sample image** to get started.")
        st.stop()

    with info_col:
        st.caption(
            f"Loaded **{input_name}** — `{input_img.width} × {input_img.height}` px"
            + (" · Test simulation enabled" if simulate else " · Direct enhancement mode")
        )

    # Optionally limit very large images only with a heads-up
    if input_img.width * input_img.height > 2048 * 2048:
        st.warning("Large image detected (>4 MP). Keep tiling enabled to avoid excessive RAM usage on CPU.")

    if not selected_specs:
        st.warning("Select at least one model in the sidebar.")
        st.stop()

    # Prepare references if any RefSR model is selected
    refs_tensor = None
    ref_pils: list[Image.Image] = []
    if needs_refsr:
        if ref_source == "Upload custom references" and uploaded_refs:
            pil_list = [Image.open(f).convert("RGB") for f in uploaded_refs[:12]]
            refs_tensor, ref_pils = prepare_custom_refs(pil_list, ref_size=128)
        else:
            if ref_source == "Upload custom references":
                st.caption("No custom references uploaded yet — using random candidates from the dataset pool.")
            try:
                refs_tensor, ref_pils = cached_dataset_refs(k=ref_k, seed=int(ref_seed))
            except FileNotFoundError as exc:
                st.error(str(exc))
                st.stop()

    # ------------------------------------------------------------------
    # Single-model Enhance View
    # ------------------------------------------------------------------
    if mode == "Enhance Image":
        spec = selected_specs[0]
        run_btn = st.button("Enhance Image", type="primary")
        run_key = (
            spec.id, input_name, input_img.size, simulate, blur_sigma, gauss_std, sparse_ratio, sim_seed,
            use_tiling, tile_size, overlap, ref_source, ref_k, ref_seed, ref_tau,
            fill_strength, genfill_center_hole, len(uploaded_refs),
        )
        if run_btn or st.session_state.get("auto_ran_key") != run_key:
            with st.spinner(f"Running {spec.label} on CPU..."):
                model, _, meta = cached_load_model(spec.id)
                res = run_enhancement(
                    model,
                    spec,
                    input_img,
                    simulate=simulate,
                    blur_sigma=blur_sigma,
                    gauss_std=gauss_std,
                    sparse_ratio=sparse_ratio,
                    sparse_scale=sparse_scale,
                    use_tiling=use_tiling,
                    tile_size=tile_size,
                    overlap=overlap,
                    refs_tensor=refs_tensor,
                    tau=ref_tau,
                    fill_strength=fill_strength,
                    genfill_center_hole=genfill_center_hole,
                    seed=int(sim_seed),
                )
            st.session_state["last_single"] = (spec, meta, res)
            st.session_state["auto_ran_key"] = run_key

        if "last_single" in st.session_state:
            spec, meta, res = st.session_state["last_single"]
            m_cols = st.columns(5 if simulate else 3)
            m_cols[0].metric("Input Size", f"{input_img.width}×{input_img.height}")
            m_cols[1].metric("Output Size", f"{res['output'].width}×{res['output'].height}")
            m_cols[2].metric("Inference Time", f"{res['elapsed_ms']:.1f} ms")
            if simulate:
                m_cols[3].metric(
                    "PSNR",
                    f"{res['out_psnr']:.2f} dB",
                    f"{res['psnr_gain']:+.2f} dB vs baseline",
                )
                m_cols[4].metric(
                    "MAE",
                    f"{res['out_mae']:.2f}",
                    f"{res['out_mae'] - res['base_mae']:+.2f}",
                    delta_color="inverse",
                )

            if simulate and res["gt"] is not None:
                c1, c2, c3 = st.columns(3)
                c1.image(res["baseline"], caption=f"Degraded / Bicubic ({res['base_psnr']:.2f} dB)", width="stretch")
                c2.image(res["output"], caption=f"{spec.label} ({res['out_psnr']:.2f} dB)", width="stretch")
                c3.image(res["gt"], caption="Original Ground Truth", width="stretch")
            else:
                c1, c2 = st.columns(2)
                c1.image(
                    res["baseline"],
                    caption=f"Input ({'Bicubic ' + str(spec.scale) + '× baseline' if spec.scale > 1 else 'Original'})",
                    width="stretch",
                )
                c2.image(res["output"], caption=f"Enhanced — {spec.label}", width="stretch")

            st.download_button(
                label=f"Download Enhanced PNG ({res['output'].width}×{res['output'].height})",
                data=pil_to_png_bytes(res["output"]),
                file_name=f"{input_name}_{spec.id}.png",
                mime="image/png",
                type="primary",
            )

            if spec.arch in ("refsr", "ref_genfill"):
                _render_refsr_debug(res["debug"], ref_pils)

    # ------------------------------------------------------------------
    # Multi-model Compare View
    # ------------------------------------------------------------------
    else:
        if st.button("Run Comparison", type="primary"):
            results_list: list[tuple[ModelSpec, dict[str, Any]]] = []
            progress = st.progress(0.0, text="Starting comparison...")
            for i, spec in enumerate(selected_specs):
                progress.progress(i / len(selected_specs), text=f"Running {spec.label}...")
                model, _, _ = cached_load_model(spec.id)
                res = run_enhancement(
                    model,
                    spec,
                    input_img,
                    simulate=simulate,
                    blur_sigma=blur_sigma,
                    gauss_std=gauss_std,
                    sparse_ratio=sparse_ratio,
                    sparse_scale=sparse_scale,
                    use_tiling=use_tiling,
                    tile_size=tile_size,
                    overlap=overlap,
                    refs_tensor=refs_tensor,
                    tau=ref_tau,
                    fill_strength=fill_strength,
                    genfill_center_hole=genfill_center_hole,
                    seed=int(sim_seed),
                )
                results_list.append((spec, res))
            progress.empty()
            st.session_state["last_compare"] = results_list

        if "last_compare" in st.session_state and st.session_state["last_compare"]:
            results_list = st.session_state["last_compare"]

            rows = []
            for spec, res in results_list:
                row: dict[str, Any] = {
                    "Model": spec.label,
                    "Scale": f"{spec.scale}×",
                    "Output": f"{res['output'].width}×{res['output'].height}",
                    "Time (ms)": round(res["elapsed_ms"], 1),
                }
                if simulate and "out_psnr" in res:
                    row["PSNR (dB)"] = round(res["out_psnr"], 2)
                    row["Gain vs Baseline"] = f"{res['psnr_gain']:+.2f} dB"
                    row["MAE"] = round(res["out_mae"], 2)
                rows.append(row)

            st.markdown("#### Comparison Metrics")
            st.dataframe(rows, width="stretch", hide_index=True)

            # Display side-by-side grid (up to 3 per row)
            st.markdown("#### Visual Outputs")
            grid_items: list[tuple[str, Image.Image, str | None, bytes | None]] = []
            first_res = results_list[0][1]
            grid_items.append(
                (
                    "Baseline (Bicubic / Input)"
                    + (f" · {first_res['base_psnr']:.2f} dB" if simulate and "base_psnr" in first_res else ""),
                    first_res["baseline"],
                    None,
                    None,
                )
            )
            for spec, res in results_list:
                cap = spec.label
                if simulate and "out_psnr" in res:
                    cap += f" · {res['out_psnr']:.2f} dB ({res['psnr_gain']:+.2f})"
                grid_items.append((cap, res["output"], f"{input_name}_{spec.id}.png", pil_to_png_bytes(res["output"])))

            if simulate and first_res["gt"] is not None:
                grid_items.append(("Original Ground Truth", first_res["gt"], None, None))

            cols_per_row = min(3, len(grid_items))
            for start in range(0, len(grid_items), cols_per_row):
                row_items = grid_items[start : start + cols_per_row]
                cols = st.columns(cols_per_row)
                for col, (caption, img, fname, png_bytes) in zip(cols, row_items):
                    with col:
                        st.image(img, caption=caption, width="stretch")
                        if fname and png_bytes:
                            st.download_button(
                                label="Download PNG",
                                data=png_bytes,
                                file_name=fname,
                                mime="image/png",
                                key=f"dl_{fname}_{start}",
                            )
