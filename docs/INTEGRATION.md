# Integrated graph training

Run `bash validate_integrated.sh` from the repository root. The example initializes the original graph architecture and runs three AdamW updates on two synthetic graphs of 16 nodes each. It checks parameter changes in the graph, node-state, temporal and readout modules. The inputs have 445 values and 445 observation indicators, with 12 months of 137 historical variables.

The synthetic graph and targets do not represent Montréal. The staged H1 example is described separately in [STAGED_TRAINING.md](STAGED_TRAINING.md). Neither example is a full benchmark replication.

The cohort and graph builders have been import-tested. The raw-data reconstruction has not been executed. See [RECONSTRUCTION.md](RECONSTRUCTION.md) for the remaining data requirements.
