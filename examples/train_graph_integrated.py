"""Synthetic G2.2 graph + temporal + factorized training, not historical replay."""
import csv
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn import schemas
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.data import information_enriched_history_adapter as a
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas import provenance as p
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.history_inputs import HistoricalSequenceInputs
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.memory.schemas.temporal_coordinates import AbsoluteTemporalCoordinates
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.schemas import CompleteModelInputs
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.model.g22_architecture_factory import G22FirstExperimentArchitectureConfig, build_g22_hazard_modules, build_g22_first_experiment_runtime
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.hazard.hazard_query_encoder import HazardQueryContext, ScopedHazardQueryTensor
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.step import build_run_metadata
from urban_resilience_models.v2_hazard_conditioned_functional_ugnn.training.ranking_losses import composite_temporal_ranking_loss, CompositeRankingLossConfig

def build_fixture():
    torch.set_num_threads(1); torch.manual_seed(101)
    cfg=G22FirstExperimentArchitectureConfig(); device=torch.device('cpu'); dtype=torch.float32
    rows=list(csv.DictReader((Path(__file__).resolve().parents[1]/'docs/FEATURE_DICTIONARY.csv').open()))
    current=tuple(r['feature'] for r in rows if r['view']=='current'); history=tuple(r['feature'] for r in rows if r['view']=='history')
    n=16; g=2; k=n*g; batch=torch.arange(g).repeat_interleave(n); ids=tuple(f'synthetic-{i}' for i in range(k)); fp='a'*64
    blocks=[]; contracts=[]
    for name,rid,w in zip(cfg.relation_names,cfg.stable_relation_ids,cfg.relation_edge_attribute_dims):
        edges=np.array([(i,(i+1)%n) for i in range(n)]+([( (i+1)%n,i) for i in range(n)] if name!='d8_surface_flow' else [])).T
        e=edges.shape[1]; blocks.append(dict(name=name,attribute_names=[f'a{i}' for i in range(w)],edge_index=edges,edge_attributes=np.ones((e,w)),edge_attribute_mask=np.ones((e,w),bool),semantic_edge_weight=np.ones(e)))
        contracts.append(dict(relation_name=name,stable_relation_id=rid))
    ep=a.pack_relation_blocks(relation_blocks=blocks,graph_count=g,node_count=n,device=device,dtype=dtype); registry=a.compile_g22_relation_registry(contracts)
    dt=lambda m:datetime(2024,m,1,tzinfo=timezone.utc)
    temporal=schemas.TemporalMetadata(origin_time=(dt(1),)*g,history_start_time=(datetime(2023,2,1,tzinfo=timezone.utc),)*g,history_end_time=(dt(1),)*g,feature_availability_cutoff=(dt(1),)*g,target_start_time_by_graph_target=((dt(2),),)*g,target_end_time_by_graph_target=((dt(3),),)*g)
    target=(torch.arange(k)%7).float().reshape(-1,1); mask=torch.ones_like(target,dtype=torch.bool)
    graph=schemas.UrbanGraphBatch(external_node_ids=ids,node_batch_index=batch,hazard_ids=torch.full((g,),120,dtype=torch.long),hazard_scope='graph',temporal=temporal,contract_versions=schemas.ContractVersions.current(),metadata=schemas.BatchMetadata(dataset_version='synthetic',graph_version='synthetic',split_by_graph=('train',)*g,experiment_name='synthetic',extra_metadata={'graph_indices':[1,2]}),target_names=('water_drainage_count',),target_horizons=('next_1_month',),node_features=torch.cat((torch.randn(k,445),torch.ones(k,445)),1),feature_names=tuple(x+'__value' for x in current)+tuple(x+'__observed' for x in current),graph_ptr=torch.arange(0,k+1,n),targets=target,target_mask=mask,allow_cross_graph_edges=False,**{x:ep[x] for x in ('edge_index','edge_relation_type','edge_attributes','semantic_edge_weight','external_edge_ids','edge_batch_index','edge_attribute_names')})
    h=HistoricalSequenceInputs(history=torch.randn(k,12,137),timestep_mask=torch.ones(k,12,dtype=torch.bool),node_axis=p.TemporalNodeAxis(node_ids=ids,node_batch_index=batch,graph_count=g,graph_ids=('g0','g1'),source_fingerprint=fp),feature_axis=p.TemporalFeatureAxis(feature_names=history,source_fingerprint=fp),temporal_coordinates=AbsoluteTemporalCoordinates(values=torch.tensor([a.unix_days_for_month(f'2023-{m:02d}') for m in range(2,13)]+[a.unix_days_for_month('2024-01')]).repeat(k,1),unit='unix_days',layout='event_sequence',chronological_order='oldest_to_newest',duplicate_policy='error'),source_provenance=p.MemorySourceProvenance(source_name='synthetic',source_kind='synthetic',source_fingerprint=fp),feature_observed_mask=torch.ones(k,12,137,dtype=torch.bool),padding_direction='left',missing_value_policy='finite_placeholder_with_mask',zero_length_policy='error',history_name='synthetic')
    emb,q=build_g22_hazard_modules(cfg,random_seed=101,device=device,dtype=dtype)
    def inputs():
        lookup=emb.lookup_graph_hazards_for_nodes(('pluvial_flood',)*g,batch)
        query=q(lookup,context=HazardQueryContext(month_indices=ScopedHazardQueryTensor(values=torch.full((g,),2),scope='graph',name='month'),forecast_horizon_steps=ScopedHazardQueryTensor(values=torch.ones(g),scope='graph',name='horizon')))
        return CompleteModelInputs(source_graph=graph,source_history=h,source_hazard_query=query,compiled_relation_registry=registry)
    model=build_g22_first_experiment_runtime(config=cfg,source_inputs=inputs(),history_feature_names=history,history_mean=torch.zeros(137),history_std=torch.ones(137),random_seed=101,device=device,dtype=dtype,hazard_embedding=emb,hazard_query_encoder=q)
    return model, inputs, cfg, history, target, mask, batch

def main():
    model, inputs, cfg, history, target, mask, batch = build_fixture()
    params=[v for v in model.parameters() if v.requires_grad]; opt=torch.optim.AdamW(params,lr=.001,weight_decay=.0001)
    before={name:v.detach().clone() for name,v in model.complete_model.named_parameters()}
    for _ in range(3):
        opt.zero_grad(); inp=inputs(); meta=build_run_metadata(inp,experiment_name='synthetic',run_id='synthetic',random_seed=101,configuration=cfg.to_dict()); out=model.complete_model(inp,run_metadata=meta,require_current_contract_versions=False)
        loss=composite_temporal_ranking_loss(out.prediction_mean,out.ranking_score,target,mask,batch,config=CompositeRankingLossConfig()).total
        assert torch.isfinite(loss); loss.backward(); torch.nn.utils.clip_grad_norm_(params,1.); opt.step()
    changed=[name for name,v in model.complete_model.named_parameters() if not torch.equal(v,before[name])]
    for part in ('message_passing','ordered_temporal','factorized_readout','node_state'):
        assert any(part in name for name in changed), (part,changed)
    print('Integrated G2.2 graph, memory, GRU and readout optimization PASS')
if __name__=='__main__': main()
