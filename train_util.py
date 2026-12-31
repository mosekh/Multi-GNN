# This file has been modified by mosekh (December 2026).
# Original work: IBM Multi-GNN, https://github.com/IBM-Labs/Multi-GNN (Apache License 2.0).
# Changes (issue numbers refer to https://github.com/mosekh/Multi-GNN/issues):
# - Support PyTorch Geometric 2.7 and later (#2).
# - Use the evaluation mode during evaluation (#5).
# - Store edge ids as integers (#7).
# - Include all seed edges in training and evaluation (#9).
# - Report precision, recall (#15) and f1_main (#17).

import torch
import tqdm
from torch_geometric.transforms import BaseTransform
from typing import Union
from torch_geometric.data import Data, HeteroData
from torch_geometric.loader import LinkNeighborLoader
from sklearn.metrics import f1_score, precision_score, recall_score
import json
from util import get_main_days

class AddEgoIds(BaseTransform):
    r"""Add IDs to the centre nodes of the batch.
    """
    def __init__(self):
        pass

    def forward(self, data: Union[Data, HeteroData]):
        x = data.x if not isinstance(data, HeteroData) else data['node'].x
        device = x.device
        ids = torch.zeros((x.shape[0], 1), device=device)
        if not isinstance(data, HeteroData):
            nodes = torch.unique(data.edge_label_index.view(-1)).to(device)
        else:
            nodes = torch.unique(data['node', 'to', 'node'].edge_label_index.view(-1)).to(device)
        ids[nodes] = 1
        if not isinstance(data, HeteroData):
            data.x = torch.cat([x, ids], dim=1)
        else: 
            data['node'].x = torch.cat([x, ids], dim=1)
        
        return data

def extract_param(parameter_name: str, args) -> float:
    """
    Extract the value of the specified parameter for the given model.
    
    Args:
    - parameter_name (str): Name of the parameter (e.g., "lr").
    - args (argparser): Arguments given to this specific run.
    
    Returns:
    - float: Value of the specified parameter.
    """
    file_path = './model_settings.json'
    with open(file_path, "r") as file:
        data = json.load(file)

    return data.get(args.model, {}).get("params", {}).get(parameter_name, None)

def add_arange_ids(data_list):
    '''
    Store the index of each transaction as an integer id to find seed edges in training, validation and testing.
    The ids are kept separate from the float32 edge features, which cannot represent integers above 2^24 exactly.

    Args:
    - data_list (str): List of tr_data, val_data and te_data.
    '''
    for data in data_list:
        store = data['node', 'to', 'node'] if isinstance(data, HeteroData) else data
        store.edge_id = torch.arange(store.edge_index.shape[1])

def attach_seed_edges(batch, data, inds):
    '''
    Add the seed edges that have not been sampled to the batch, so that every seed edge gets a prediction.

    Args:
    - batch: Batch created by the LinkNeighborLoader (modified in place).
    - data: Graph from which the batch was sampled.
    - inds: Indices (in data) of the edges that the loader iterates over.

    Returns:
    - mask: Boolean mask that selects the seed edges among the edges of the batch.
    '''
    b = batch['node', 'to', 'node'] if isinstance(batch, HeteroData) else batch
    d = data['node', 'to', 'node'] if isinstance(data, HeteroData) else data

    #select the seed edges from which the batch was created
    seed_ids = inds.detach().cpu()[b.input_id.detach().cpu()]
    mask = torch.isin(b.edge_id, seed_ids)

    #add the seed edges that have not been sampled to the batch
    missing = ~torch.isin(seed_ids, b.edge_id)
    if missing.any():
        missing_ids = seed_ids[missing]
        #edge_label_index contains the end points of the seed edges as node indices of the batch
        b.edge_index = torch.cat((b.edge_index, b.edge_label_index[:, missing]), 1)
        b.edge_attr = torch.cat((b.edge_attr, d.edge_attr[missing_ids]), 0)
        b.y = torch.cat((b.y, d.y[missing_ids]), 0)
        b.edge_id = torch.cat((b.edge_id, missing_ids), 0)
        mask = torch.cat((mask, torch.ones(missing_ids.shape[0], dtype=torch.bool)))

    assert int(mask.sum()) == seed_ids.shape[0], 'Every seed edge must be in the batch exactly once.'
    return mask

def get_loaders(tr_data, val_data, te_data, tr_inds, val_inds, te_inds, transform, args):
    if isinstance(tr_data, HeteroData):
        tr_edge_label_index = tr_data['node', 'to', 'node'].edge_index
        tr_edge_label = tr_data['node', 'to', 'node'].y


        tr_loader =  LinkNeighborLoader(tr_data, num_neighbors=args.num_neighs, 
                                    edge_label_index=(('node', 'to', 'node'), tr_edge_label_index), 
                                    edge_label=tr_edge_label, batch_size=args.batch_size, shuffle=True, transform=transform)
        
        val_edge_label_index = val_data['node', 'to', 'node'].edge_index[:,val_inds]
        val_edge_label = val_data['node', 'to', 'node'].y[val_inds]


        val_loader =  LinkNeighborLoader(val_data, num_neighbors=args.num_neighs, 
                                    edge_label_index=(('node', 'to', 'node'), val_edge_label_index), 
                                    edge_label=val_edge_label, batch_size=args.batch_size, shuffle=False, transform=transform)
        
        te_edge_label_index = te_data['node', 'to', 'node'].edge_index[:,te_inds]
        te_edge_label = te_data['node', 'to', 'node'].y[te_inds]


        te_loader =  LinkNeighborLoader(te_data, num_neighbors=args.num_neighs, 
                                    edge_label_index=(('node', 'to', 'node'), te_edge_label_index), 
                                    edge_label=te_edge_label, batch_size=args.batch_size, shuffle=False, transform=transform)
    else:
        tr_loader =  LinkNeighborLoader(tr_data, num_neighbors=args.num_neighs, batch_size=args.batch_size, shuffle=True, transform=transform)
        val_loader = LinkNeighborLoader(val_data,num_neighbors=args.num_neighs, edge_label_index=val_data.edge_index[:, val_inds],
                                        edge_label=val_data.y[val_inds], batch_size=args.batch_size, shuffle=False, transform=transform)
        te_loader =  LinkNeighborLoader(te_data,num_neighbors=args.num_neighs, edge_label_index=te_data.edge_index[:, te_inds],
                                edge_label=te_data.y[te_inds], batch_size=args.batch_size, shuffle=False, transform=transform)
        
    return tr_loader, val_loader, te_loader

def compute_metrics(ground_truth, pred, times, args):
    '''
    Computes the scores of the minority (illicit) class.
    f1_main ignores the transactions after the regular simulation period, most of which are illicit.
    '''
    main = times < get_main_days(args) * 24 * 3600
    return {
        'f1': f1_score(ground_truth, pred),
        'precision': precision_score(ground_truth, pred, zero_division=0),
        'recall': recall_score(ground_truth, pred),
        'f1_main': f1_score(ground_truth[main], pred[main])
    }

@torch.no_grad()
def evaluate_homo(loader, inds, model, data, device, args):
    '''Evaluates the model performane for homogenous graph data.'''
    model.eval()
    preds = []
    ground_truths = []
    times = []
    for batch in tqdm.tqdm(loader, disable=not args.tqdm):
        mask = attach_seed_edges(batch, data, inds)
        times.append(data.timestamps[batch.edge_id[mask]])

        with torch.no_grad():
            batch.to(device)
            out = model(batch.x, batch.edge_index, batch.edge_attr)
            out = out[mask]
            pred = out.argmax(dim=-1)
            preds.append(pred)
            ground_truths.append(batch.y[mask])
    pred = torch.cat(preds, dim=0).cpu().numpy()
    ground_truth = torch.cat(ground_truths, dim=0).cpu().numpy()
    times = torch.cat(times, dim=0).numpy()

    return compute_metrics(ground_truth, pred, times, args)

@torch.no_grad()
def evaluate_hetero(loader, inds, model, data, device, args):
    '''Evaluates the model performane for heterogenous graph data.'''
    model.eval()
    preds = []
    ground_truths = []
    times = []
    for batch in tqdm.tqdm(loader, disable=not args.tqdm):
        mask = attach_seed_edges(batch, data, inds)
        times.append(data.timestamps[batch['node', 'to', 'node'].edge_id[mask]])

        with torch.no_grad():
            batch.to(device)
            out = model(batch.x_dict, batch.edge_index_dict, batch.edge_attr_dict)
            out = out[('node', 'to', 'node')]
            out = out[mask]
            pred = out.argmax(dim=-1)
            preds.append(pred)
            ground_truths.append(batch['node', 'to', 'node'].y[mask])
    pred = torch.cat(preds, dim=0).cpu().numpy()
    ground_truth = torch.cat(ground_truths, dim=0).cpu().numpy()
    times = torch.cat(times, dim=0).numpy()

    return compute_metrics(ground_truth, pred, times, args)

def save_model(model, optimizer, epoch, args, data_config):
    # Save the model in a dictionary
    torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict()
                }, f'{data_config["paths"]["model_to_save"]}/checkpoint_{args.unique_name}{"" if not args.finetune else "_finetuned"}.tar')
    
def load_model(model, device, args, config, data_config):
    checkpoint = torch.load(f'{data_config["paths"]["model_to_load"]}/checkpoint_{args.unique_name}.tar')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    return model, optimizer