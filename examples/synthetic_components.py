"""CPU-only synthetic component check; no data or checkpoint required."""
import torch
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.ordered_temporal_encoder import OrderedTemporalEncoder, OrderedTemporalEncoderConfig
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.factorized_readout import FactorizedTemporalSpatialReadout, ExactZeroGraphResidualMixer

def main():
    torch.manual_seed(7)
    n=8
    x=torch.randn(n,12,137)
    mask=torch.ones(n,12,dtype=torch.bool); mask[0,:3]=False
    observed=mask.unsqueeze(-1).expand_as(x)
    x=x.masked_fill(~observed,0)
    for kind in ('gru','lstm','transformer'):
        encoder=OrderedTemporalEncoder(OrderedTemporalEncoderConfig(input_dim=137,hidden_dim=16,encoder_type=kind))
        state=encoder(x,mask,observed).last_valid_state
        assert state.shape==(n,16) and torch.isfinite(state).all()
        state.square().mean().backward()
        assert any(p.grad is not None for p in encoder.parameters())
        print(kind, 'forward/backward PASS')
    a,b=torch.randn(n,16),torch.randn(n,16)
    mixer=ExactZeroGraphResidualMixer(); mixed=mixer(a,b)
    assert torch.equal(mixed,a)
    mixed.sum().backward(); assert mixer.alpha.grad is not None
    readout=FactorizedTemporalSpatialReadout(graph_state_dim=16,ordered_dim=16,autoregressive_dim=4,hazard_query_dim=4)
    result=readout(base_prediction=torch.ones(n,1),graph_state=a,ordered_state=b,autoregressive_state=torch.randn(n,4),hazard_query_state=torch.randn(n,4),node_batch_index=torch.arange(n)//4,graph_count=2,graph_delta_alpha=mixer.effective_alpha)
    assert result.prediction.shape==(n,1) and torch.isfinite(result.prediction).all()
    result.prediction.sum().backward()
    print('graph residual and factorized readout PASS')
if __name__=='__main__': main()
