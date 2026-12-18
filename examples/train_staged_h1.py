"""Fresh synthetic H1 stage-chain exercise; not a historical benchmark replay."""
import importlib
import importlib.util
import sys
from pathlib import Path
import torch
from train_graph_integrated import build_fixture
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas import provenance
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.step import build_run_metadata
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.ranking_losses import composite_temporal_ranking_loss, CompositeRankingLossConfig
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.ordered_temporal_encoder import OrderedTemporalEncoder, OrderedTemporalEncoderConfig
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.factorized_readout import FactorizedTemporalSpatialReadout
ROOT=Path(__file__).resolve().parents[1]
HIST=ROOT/'controlled/P1_FINAL_GRAPH_REAL_PERM_OFF_CLOSURE_v1_11/vendor/historical'
PIN=ROOT/'training/P1_H1_GRU_DRIVER_V1_1/pinned'
def load(folder, prefix):
    path=next(folder.glob(prefix+'*.py')); name='staged_'+prefix
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod); return mod

def main():
    model, inputs, cfg, history, target, mask, batch=build_fixture()
    pre=load(HIST,'03b'); ce=load(HIST,'05a'); fc=load(HIST,'06a'); arch=load(PIN,'phase2r'); capture=load(PIN,'phase2b'); ds=load(PIN,'09a')
    device=torch.device('cpu'); dtype=torch.float32
    complete=model.complete_model
    path,urban=pre.find_unique_urban_memory_encoder(complete)
    mc=importlib.import_module('urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.config')
    um=importlib.import_module('urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.urban_memory_encoder.urban_memory_encoder')
    tr,_=pre.build_replacement_urban(old_urban=urban,sequence_config=pre.build_transformer_sequence_config(mc),urban_module=um,device=device,dtype=dtype)
    spec=pre.choose_capacity_control(old_urban=urban,target_params=pre.count_parameters(tr.sequence_encoder),memory_config_module=mc,urban_module=um)
    new,_=pre.build_replacement_urban(old_urban=urban,sequence_config=pre.build_control_sequence_config(mc,hidden_dim=spec['hidden_dim'],num_hidden_layers=spec['num_hidden_layers']),urban_module=um,device=device,dtype=dtype)
    pre.replace_child(complete,path,new)
    runtime={'bundle':model}
    ce.install_hard_routed_experts(runtime=runtime,base_arm='C_CAPACITY_MLP',preflight=pre,provenance_module=provenance,device=device,dtype=dtype)
    def forward():
        inp=inputs(); meta=build_run_metadata(inp,experiment_name='synthetic',run_id='synthetic',random_seed=101,configuration=cfg.to_dict()); return complete(inp,run_metadata=meta,require_current_contract_versions=False)
    def optimize(params,fn,label):
        params=list(params); before=[p.detach().clone() for p in params]; opt=torch.optim.AdamW(params,lr=.001,weight_decay=.0001)
        for step in range(3):
            opt.zero_grad(); pred,rank=fn(); loss=composite_temporal_ranking_loss(pred,rank,target,mask,batch,config=CompositeRankingLossConfig(random_seed=101),sampling_step=step*3).total; assert torch.isfinite(loss); loss.backward(); torch.nn.utils.clip_grad_norm_(params,1.); opt.step()
        assert any(not torch.equal(p,b) for p,b in zip(params,before)),label
        print(label+' PASS',flush=True)
    def base():
        o=forward(); return o.prediction_mean,o.ranking_score
    model.train(True); optimize((p for p in model.parameters() if p.requires_grad),base,'CE capacity control and hard-routed expert')
    model.train(False)
    for p in model.parameters(): p.requires_grad_(False); p.grad=None
    fc.install_hybrid_branch(runtime=runtime,preflight=pre,provenance_module=provenance,kind='pointwise_capacity',hcap_width=353,branch_seed=101,device=device,dtype=dtype)
    branch=new.sequence_encoder._p1_hybrid_branch
    assert sum(p.numel() for p in branch.parameters())==106549
    frozen=[(p,p.detach().clone()) for p in model.parameters() if not p.requires_grad]
    branch.train(True); optimize(branch.parameters(),base,'F-cap frozen CE residual')
    assert all(torch.equal(p,v) for p,v in frozen)
    model.train(False)
    cap=capture.FactorizedCapture(complete); cap.install()
    try:
        with torch.no_grad(): forward()
        c=cap.last
    finally: cap.uninstall()
    h=inputs().source_history
    sample={k:c[k] for k in ('base_prediction','graph_state','autoregressive_state','hazard_query_state','node_batch_index','graph_count','aggregation_mask')}
    sample.update(history_values=h.history,history_observed_mask=h.feature_observed_mask,history_timestep_mask=h.timestep_mask)
    dims=dict(history_width=137,sequence_length=12,graph_dim=64,ordered_dim=128,ar_dim=64,query_dim=64,readout_hidden_dim=128)
    g=arch.build_pure_suffix('G',ordered_cls=OrderedTemporalEncoder,ordered_config_cls=OrderedTemporalEncoderConfig,factorized_cls=FactorizedTemporalSpatialReadout,dims=dims,device=device,dtype=dtype,encoder_seed=101,readout_seed=211)
    def suffix(m):
        _,r=m(sample); return r.prediction,r.ranking_score
    optimize(g.parameters(),lambda:suffix(g),'GRU on live F-cap representations')
    gt=arch.build_residual_suffix_from_mature_g('R_ATTN',mature_g_suffix=g,branch_seed=101,device=device,dtype=dtype)
    frozen_gt=[(p,p.detach().clone()) for p in gt.parameters() if not p.requires_grad]
    optimize(gt.branch.parameters(),lambda:suffix(gt),'Attention on trained frozen GRU')
    assert all(torch.equal(p,v) for p,v in frozen_gt)
    gt.eval()
    with torch.no_grad(): _,r=gt(sample)
    b=ds.DeepSetsResidual(320); assert ds.parameter_count(b)==71364
    def set_forward():
        out=b(x=r.fused_node_state,membership=batch,graph_count=2,aggregation_mask=sample['aggregation_mask'],task='H1',base_month=r.predicted_month_level,base_tract=r.predicted_tract_score); return out['prediction'],out['tract_score']
    optimize(b.parameters(),set_forward,'DeepSets on trained frozen attention')
if __name__=='__main__': main()
