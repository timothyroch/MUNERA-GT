# Checkpoint files

The public examples train from newly initialized parameters and do not require saved weights. They do not write or distribute original experiment checkpoints.

`tools/verify_local_chain.py` is an optional integrity check for files generated outside this repository. It verifies file SHA-256 values and parent links in a five-stage manifest. 

The historical launchers that expected original checkpoint fingerprints and run manifests are not part of the public distribution.
