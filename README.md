# CoherenceCross

CoherenceCross measures internal optical reflections in inert transparent laminates from native spectral-domain optical-coherence camera archives. It retains each original spectrum, detector coverage raster, calibration file, and optional independent optical witness with its exact SHA-256.

## Start locally

Run the workbench with Docker Compose and open `http://127.0.0.1:20793`.

```sh
./start.sh
docker compose ps
curl -fsS http://127.0.0.1:20793/health
```

The Compose build installs the bundled pinned Python 3.11 wheels with networking disabled. The base runtime is pinned by its image digest. The application stores data in the `coherecross-293-originals` named volume. Set `COHERECROSS_HOST_PORT` and `COHERECROSS_VOLUME` to use a separate local workbench or disposable inspection volume.

The offline smoke script exercises actual original ZIP reads, measured optical quantities, saved figures, replay, and case export/restore.

```sh
python3.11 scripts/offline_env.py scripts/formal_check.py
```

## Measure an original

Open **Two-plane laminate** from the sidebar. The depth section uses the native wavenumber calibration; the vertical axis is one-way optical delay in millimeters. Select a section column to open its A-line profile. Use **Camera word** to inspect a detector value and **Two interface delays** to measure optical separation. **Detector coverage** preserves the distinction between measured and unavailable pixels.

Open **Laminate at +20°**. Return to the first original, select **Normal and tilted thickness** and choose the angled acquisition. The calculation uses the documented angle, paired corresponding surface A-lines, and independent optical delay uncertainty. A custom pairing can be provided under **Optical settings**. The model assumes two-plane isotropic material within its applicable optical convention. For known material index, use the single-acquisition **Layer with known index** and supply the independently measured index.

Open **Detector and phase standards** for actual wavelength marks, physical step references, point-spread width, sensitivity, independent detector dark and gain, axial sign, polarization, and timed mirror calibration. Open **Measured parallel sections** for original lateral positions, en face depth slabs, and repeated acquisitions. The volume projections render the actual sparse Y positions. Use **Lateral optical target** and **Second optical objective** for actual line-pair contrast and spot-edge comparisons.

Under **Optical settings**, enter fields as JSON. Set `spectrometer_native_bin_range` to two native camera column boundaries. Set `native_station_interval` to the first A-line and exclusive ending line. Set `physical_wavenumber_window` to `hann`, `rectangular`, `tukey`, or `blackman`. Set `measured_optical_volume_depth_slab_mm` to a pair of one-way delay limits for volume projections.

## Retain source and result

**Inspect ZIP** checks a camera or witness package before writing it to the ledger. **Retain original** stores the original ZIP bytes. **Original members** opens the individual recorded files. **Verify original** rechecks the exact retained members, saved reading identities, and linked independent originals. Independent optical instrument ZIPs can be linked to a camera original and read in their own witness panel.

Enter a reading name and choose **Save reading**. Open the saved reading to export CSV or, for eligible images and profiles, PNG. **Verify replay** reruns the measurement with the retained settings and compares measured fields. **Export case** packages the exact camera originals, linked witnesses, and saved readings. Use **Portable cases** to verify and restore it in another local workbench.

## Optical original format

The native ZIP contains `coherence-original.json` with a supported spectral acquisition format, optional original channel file names, and a SHA-256 inventory for every original member. Native detector camera images are single-plane unsigned 16-bit PNG or TIFF. The camera calibration includes a monotonic physical wavenumber for every detector column. Optional files include original coverage, separately acquired quadrature, known calibration specimens, physical timing, and stage references. The archived ZIP preserves byte-exact source files.

Teaching acquisitions contain procedural observations of passive materials. They demonstrate original input, calibration, measurement, and missing-data behavior. The workbench requires separately acquired quadrature to assign signed depths and documented independent material geometry to translate optical delay into physical material thickness.
