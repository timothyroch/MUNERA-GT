# Independent temporal training demonstration

Run `bash validate_training.sh` with the validation dependencies installed. This CPU-only example initializes the original 211,458-parameter GRU/readout suffix from scratch, optimizes it with the recovered composite objective, then initializes the original three hard-routed attention experts and optimizes each using the recovered LambdaNDCG objective. It checks parameter updates, isolation between experts and preservation of the frozen parent. Synthetic cached graph states, autoregressive states and hazard queries are generated in memory. No original data, checkpoint or run report is loaded or written.

This is not the full training pipeline: the synthetic cached states replace the upstream graph backbone outputs, and three demonstration steps do not represent the manuscript training schedule. 
