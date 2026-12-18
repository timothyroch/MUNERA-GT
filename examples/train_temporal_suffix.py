"""Train the recovered G suffix and hazard-specific attention experts on synthetic cached inputs.
This is a suffix-only demonstration, not a full manuscript training run.
"""
import copy
import sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'training/P1_H1_GRU_DRIVER_V1_1/pinned'))
sys.path.insert(0, str(ROOT/'controlled/MUNERA_HISTORICAL_GT_LAMBDA_TRAIN_V13/vendor'))
import phase2r_architectures_v1 as arch
import hard_expert_architecture_v1 as experts
import lambdandcg100_objective_v2 as aligned
import metric_sensitivity_replay_v1 as evaluator
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.ordered_temporal_encoder import OrderedTemporalEncoder, OrderedTemporalEncoderConfig
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.factorized_readout import FactorizedTemporalSpatialReadout
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training import ranking_losses as losses

def main():
    torch.set_num_threads(1)
    torch.manual_seed(101)
    n=16
    group=torch.arange(n)//8
    sample=dict(history_values=torch.randn(n,12,137),history_timestep_mask=torch.ones(n,12,dtype=torch.bool),history_observed_mask=torch.ones(n,12,137,dtype=torch.bool),base_prediction=torch.ones(n,1),graph_state=torch.randn(n,64),autoregressive_state=torch.randn(n,64),hazard_query_state=torch.randn(n,64),node_batch_index=group,graph_count=2,aggregation_mask=torch.ones(n,dtype=torch.bool))
    target=torch.arange(n,dtype=torch.float32).reshape(n,1)%7
    mask=torch.ones_like(target,dtype=torch.bool)
    dims=dict(history_width=137,sequence_length=12,graph_dim=64,ordered_dim=128,ar_dim=64,query_dim=64,readout_hidden_dim=128)
    model=arch.build_pure_suffix('G',ordered_cls=OrderedTemporalEncoder,ordered_config_cls=OrderedTemporalEncoderConfig,factorized_cls=FactorizedTemporalSpatialReadout,dims=dims,device=torch.device('cpu'),dtype=torch.float32,encoder_seed=101,readout_seed=211)
    assert arch.count_parameters(model)==211458
    def step(model, opt, task=None):
        opt.zero_grad()
        _,r=model(sample,task=task) if task else model(sample)
        if task:
            loss=aligned.aligned_composite_temporal_ranking_loss(r.prediction,r.ranking_score,target,mask,group,historical_losses_module=losses,evaluator=evaluator,historical_config=losses.CompositeRankingLossConfig(),absolute_graph_indices=(1,2),allowed_absolute_graph_indices=(1,2),sampling_step=0).total
        else:
            loss=losses.composite_temporal_ranking_loss(r.prediction,r.ranking_score,target,mask,group,config=losses.CompositeRankingLossConfig()).total
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    before=copy.deepcopy(model.state_dict())
    for _ in range(3): step(model,opt)
    assert any(not torch.equal(v,before[k]) for k,v in model.state_dict().items())
    print('Fresh GRU suffix optimization PASS')
    m=experts.build_expert_family(arch,model,'R_HARD_EXPERT_ATTN',dict(H1=101,H2=102,H3=103),torch.device('cpu'),torch.float32)
    experts.assert_fresh_zero_residual_initialization(m)
    m.train()
    frozen=copy.deepcopy(m.gru_encoder.state_dict()),copy.deepcopy(m.factorized_readout.state_dict())
    for task in experts.TASKS:
        before=copy.deepcopy(m.experts.state_dict())
        opt=torch.optim.AdamW(m.expert_parameters(task),lr=.001,weight_decay=.0001)
        step(m,opt,task)
        after=m.experts.state_dict()
        assert any(not torch.equal(v,before[k]) for k,v in after.items() if k.startswith(task+'.'))
        assert all(torch.equal(v,before[k]) for k,v in after.items() if not k.startswith(task+'.'))
    assert all(torch.equal(v,frozen[0][k]) for k,v in m.gru_encoder.state_dict().items())
    assert all(torch.equal(v,frozen[1][k]) for k,v in m.factorized_readout.state_dict().items())
    print('Three LambdaNDCG hazard experts optimize independently; frozen parent unchanged PASS')
if __name__=='__main__': main()
