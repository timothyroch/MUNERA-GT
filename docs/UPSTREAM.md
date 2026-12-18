# Upstream preprocessing

Recovered source candidates, not an executed raw-data reconstruction. Acquire source data independently; do not commit inputs or outputs. Scripts retain original relative paths and may require intermediate files and geospatial dependencies.

## Included
- `era5_land/01_download_era5_land_arco.py`
- `era5_land/02_inspect_era5_land_arco.py`
- `era5_land/03_prepare_era5_land.py`
- `era5_land/04_attach_era5_land_to_tracts.py`
- `era5_land/05_download_era5_land_cds_supplement.py`
- `era5_land/06_inspect_era5_land_cds_supplement.py`
- `era5_land/07_prepare_era5_land_cds_supplement.py`
- `era5_land/08_build_era5_land_complete.py`
- `era5_land/09_attach_era5_land_complete_to_tracts.py`
- `montreal_cuvettes_retention_eau_ruissellement/01_inspect_cuvettes.py`
- `montreal_cuvettes_retention_eau_ruissellement/02_prepare_cuvettes.py`
- `montreal_cuvettes_retention_eau_ruissellement/03_intersect_cuvettes_with_benchmark_tracts.py`
- `montreal_cuvettes_retention_eau_ruissellement/04_reconstruct_physical_cuvettes.py`
- `montreal_cuvettes_retention_eau_ruissellement/05_validate_source_polygon_semantics.py`
- `montreal_cuvettes_retention_eau_ruissellement/06_build_training_ready_cuvette_features.py`
- `montreal_heat_islands/01_inspect_heat_islands.py`
- `montreal_heat_islands/02_build_heat_island_tract_features.py`
- `montreal_wastewater_overflows/01_inspect_overflow_inputs.py`
- `montreal_wastewater_overflows/02_link_overflow_sites_to_tracts.py`
- `montreal_wastewater_overflows/02_link_overflow_sites_to_tracts_v2_1.py`
- `montreal_wastewater_overflows/03_resolve_remaining_site_locations.py`
- `montreal_wastewater_overflows/03_resolve_remaining_site_locations_v3_2.py`
- `montreal_wastewater_overflows/04_inspect_historical_overflow_inputs.py`
- `montreal_wastewater_overflows/05_build_historical_wastewater_memory.py`
- `montreal_wastewater_overflows/06_validate_v22_overflow_source.py`
- `montreal_wastewater_overflows/07_prepare_v22_overflow_history.py`
- `nrcan_nhn_montreal_water/01_select_nhn_work_units.py`
- `nrcan_nhn_montreal_water/02_acquire_nhn_fgdb.py`
- `nrcan_nhn_montreal_water/03_prepare_montreal_water_polygons.py`
- `quebec_canopy/01_inspect_canopy_inputs.py`
- `quebec_canopy/02_select_mhc_tiles.py`
- `quebec_canopy/02b_select_montreal_mhc_tiles.py`
- `quebec_canopy/03_download_selected_mhc_tiles.py`
- `quebec_canopy/03_process_montreal_mhc_tiles_streaming.py`
- `quebec_canopy/03b_process_montreal_canopy_with_inspq_mask.py`
- `quebec_canopy/04_finalize_montreal_canopy_features.py`
- `quebec_lidar_montreal_terrain/01_inspect_lidar_inputs.py`
- `quebec_lidar_montreal_terrain/02_acquire_lidar_rasters.py`
- `quebec_lidar_montreal_terrain/03_build_lidar_terrain_features.py`
- `quebec_lidar_montreal_terrain/04_build_hydrologic_dem.py`
- `quebec_lidar_montreal_terrain/04b_diagnose_hydrologic_dem_conditioning.py`
- `quebec_lidar_montreal_terrain/04c_classify_major_hydrologic_sinks.py`
- `quebec_lidar_montreal_terrain/05_compute_surface_flow_routing.py`

## Withheld pending review
- `montreal_wastewater_overflows/05_build_historical_wastewater_memory_v5_1.py`: multiple versions

Census, Landsat, GHSL, 311 and original cohort reconstruction are not certified complete. No download or geospatial job was executed.

## Recovered cohort and graph source
The `preprocessing/urban_graph_benchmark/src/ville_hgnn` tree now includes the original cohort materializer, tract-month panel builder, split builder, graph builder, and their baseline and utility imports. These imports were executed successfully. Set `PYTHONPATH` to this `src` directory when using the scripts. Their original data/configuration contracts still need externally reconstructed inputs; successful imports do not certify data reconstruction.
