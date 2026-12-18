import hashlib
import json
import pytest
from verify_local_chain import STAGES, verify

@pytest.fixture
def chain(tmp_path):
    stages = []
    parent = None
    for stage in STAGES:
        path = tmp_path / (stage + '.pt')
        path.write_bytes(stage.encode())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        stages.append(dict(stage=stage, path=path.name, sha256=digest, parent_sha256=parent))
        parent = digest
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(dict(stages=stages)))
    return manifest, stages

def test_valid(chain):
    assert verify(chain[0])

def test_tampered(chain):
    (chain[0].parent / 'GRU.pt').write_bytes(b'changed')
    with pytest.raises(ValueError):
        verify(chain[0])

def test_parent(chain):
    manifest, stages = chain
    stages[2]['parent_sha256'] = None
    manifest.write_text(json.dumps(dict(stages=stages)))
    with pytest.raises(ValueError):
        verify(manifest)
